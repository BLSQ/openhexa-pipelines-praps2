"""One-off recovery pipeline: push the submissions deleted by mistake from the
AGR / Sous Projets Innovants / Fourrage Cultive Kobo forms (praps_mali account,
2026-11-06) back as new submissions, from the pre-deletion parquet backups dropped
into deleted_submissions/.

Field filtering strategy: rather than hard-coding which backup columns are real form
fields vs. ones computed by extract_surveys (LATITUDE/LONGITUDE/level_2.../
infrastructure_id/validation_status/column_localite), each record is filtered against
the live form's own field_xpath_map -- any column that isn't a real field of the live
form is dropped automatically, with no per-survey logic needed.

Geopoint fields are a special case: confirmed against the backups that each form's own
geopoint question (e.g. LAGR6 for AGR) is never actually filled in by enumerators (0
non-null out of 1481/191/258 rows) -- the real location only lives in Kobo's own
`_geolocation`/LATITUDE/LONGITUDE. So for any field the live schema marks as type
"geopoint", load_records() reconstructs its value from LATITUDE/LONGITUDE (in Kobo's own
"lat lon alt acc" geopoint format) whenever the backup's own value for it is empty.
"""

import io
import re
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import polars as pl
from openhexa.sdk import current_run, parameter, pipeline, workspace
from openhexa.toolbox.kobo import Api

import config


@pipeline(name="restaurer-les-soumissions-supprimees")
@parameter(
    "dry_run",
    name="Simulation (dry run)",
    help=(
        "Si activé, prépare les soumissions et affiche combien seraient envoyées, sans "
        "rien pousser vers Kobo. À désactiver une fois la simulation vérifiée."
    ),
    type=bool,
    default=True,
)
@parameter(
    "pacing_seconds",
    name="Délai entre soumissions (secondes)",
    help="Pause entre chaque soumission, pour ne pas saturer la connexion",
    type=float,
    default=0.4,
)
def upload_deleted_submissions(dry_run: bool, pacing_seconds: float):
    """Restore each survey's backed-up submissions as new Kobo submissions, skipping any
    row whose original `_uuid` is already present among the form's current live
    submissions (e.g. a manual recovery submission already made since the deletion).
    """
    api = Api(url=config.kobo_connector["url"])
    api.authenticate(token=config.kobo_connector["token"])

    for name, (form_uid, fname) in config.SURVEYS.items():
        current_run.log_info(f"--- {name} ---")
        restore_survey(api, name, form_uid, fname, dry_run, pacing_seconds)


def fetch_field_xpath_map(api: Api, form_uid: str) -> tuple:
    """Read the live form's own schema once, returning (field_xpath_map, form_version,
    geopoint_fields).

    field_xpath_map maps each flat field name to its full group-nested xpath (e.g.
    "LAGR6" -> "group2/LAGR6"), so submissions land under the correct XForm group
    structure regardless of which group a field lives in; it also doubles as the
    whitelist of real form fields used by load_records() below.

    form_version (content.settings.version) is the deployed form's own version string,
    used as the ODK submission's `version` attribute -- fetched live rather than
    hard-coded, since it's a property of the current deployment.

    geopoint_fields lists the names of every field the schema marks as type "geopoint",
    for load_records()'s LATITUDE/LONGITUDE reconstruction.
    """
    survey = api.get_survey(form_uid)
    content = survey.meta.get("content", {})

    field_xpath_map = {
        element["name"]: element["$xpath"]
        for element in content.get("survey", [])
        if "name" in element and "$xpath" in element
    }
    geopoint_fields = [
        element["name"]
        for element in content.get("survey", [])
        if element.get("type") == "geopoint" and "name" in element
    ]
    form_version = content.get("settings", {}).get("version")
    current_run.log_info(
        f"Mapped {len(field_xpath_map)} form fields to their group paths "
        f"(form version {form_version}, geopoint field(s): {geopoint_fields})"
    )
    return field_xpath_map, form_version, geopoint_fields


def fetch_live_uuids(api: Api, form_uid: str) -> set:
    """Return the `_uuid` of every submission currently live on the form, so
    restore_survey() can skip re-pushing any backed-up row that's already there.
    """
    survey = api.get_survey(form_uid)
    submissions = survey.get_data()
    return {s.get("_uuid") for s in submissions if s.get("_uuid")}


def load_records(path: Path, field_xpath_map: dict, geopoint_fields: list) -> list:
    """Read the backup parquet and return one {"_uuid": ..., "data": {...}} dict per
    row, `data` keeping only the keys that are real fields of the live form.

    Any `geopoint_fields` entry left empty by the backup (the normal case -- see module
    docstring) is reconstructed from LATITUDE/LONGITUDE, in Kobo's own geopoint format
    ("lat lon alt acc"), whenever those are available.
    """
    df = pl.read_parquet(path)
    current_run.log_info(f"Loaded {len(df)} backed-up record(s) from {path}")
    records = []
    for row in df.to_dicts():
        data = {k: v for k, v in row.items() if k in field_xpath_map}
        lat, lon = row.get("LATITUDE"), row.get("LONGITUDE")
        if lat is not None and lon is not None:
            for field in geopoint_fields:
                if not data.get(field):
                    data[field] = f"{lat} {lon} 0 0"
        records.append({"_uuid": row.get("_uuid"), "data": data})
    return records


def clean_record(data: dict) -> dict:
    """Drop null/empty fields, and assign a fresh instanceID so Kobo doesn't treat this
    push as a duplicate of a prior attempt.
    """
    clean = {
        k: v
        for k, v in data.items()
        if v is not None and str(v).strip() != "" and str(v) != "None"
    }
    clean["meta/instanceID"] = f"uuid:{uuid.uuid4()}"
    return clean


def sanitize_tag(name: str) -> str:
    """Make `name` usable as a valid XML element tag."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(name))
    if cleaned and cleaned[0].isdigit():
        cleaned = "_" + cleaned
    return cleaned


def row_to_odk_xml(
    id_string: str, version_string: str, record: dict, xpath_map: dict
) -> bytes:
    """Convert a flat {field: value} record into nested ODK submission XML, injecting
    each field under its real Kobo group path via `xpath_map`.
    """
    root = ET.Element(sanitize_tag(id_string), id=id_string, version=version_string)

    for key, value in record.items():
        target_path = key
        if "/" not in key and "." not in key:
            target_path = xpath_map.get(key, key)

        normalized_key = target_path.strip("/").strip(".").replace(".", "/")
        if not normalized_key:
            continue

        parts = normalized_key.split("/")
        current_node = root
        for part in parts[:-1]:
            sanitized_part = sanitize_tag(part)
            found = current_node.find(sanitized_part)
            current_node = (
                found
                if found is not None
                else ET.SubElement(current_node, sanitized_part)
            )

        leaf = ET.SubElement(current_node, sanitize_tag(parts[-1]))
        val_str = str(value)
        if " 00:00:00" in val_str:
            val_str = val_str.split(" ")[0]
        leaf.text = val_str

    xml_str = ET.tostring(root, encoding="utf-8")
    return b'<?xml version="1.0" encoding="utf-8"?>\n' + xml_str


def restore_survey(
    api: Api,
    name: str,
    form_uid: str,
    fname: str,
    dry_run: bool,
    pacing_seconds: float,
):
    """Restore one survey's backed-up submissions, skipping rows already live."""
    field_xpath_map, form_version, geopoint_fields = fetch_field_xpath_map(
        api, form_uid
    )
    live_uuids = fetch_live_uuids(api, form_uid)
    records = load_records(
        Path(workspace.files_path, "deleted_submissions", fname),
        field_xpath_map,
        geopoint_fields,
    )

    to_restore = [r for r in records if r["_uuid"] not in live_uuids]
    skipped = len(records) - len(to_restore)
    if skipped:
        current_run.log_warning(
            f"{name}: skipping {skipped} row(s) already present among live submissions"
        )

    if dry_run:
        current_run.log_info(
            f"{name}: dry run -- would push {len(to_restore)} submission(s); rerun with "
            "'dry_run' set to false to actually push them"
        )
        return

    success_count = 0
    error_count = 0
    for idx, row in enumerate(to_restore):
        clean_data = clean_record(row["data"])
        xml_bytes = row_to_odk_xml(form_uid, form_version, clean_data, field_xpath_map)
        files = {
            "xml_submission_file": ("submission.xml", io.BytesIO(xml_bytes), "text/xml")
        }

        response = api.session.post(config.SUBMISSION_URL, files=files)
        if response.status_code in (200, 201, 202):
            success_count += 1
            current_run.log_info(
                f"{name} [{idx + 1}/{len(to_restore)}] Success: "
                f"{clean_data['meta/instanceID']} (original uuid {row['_uuid']})"
            )
        else:
            error_count += 1
            current_run.log_warning(
                f"{name} [{idx + 1}/{len(to_restore)}] Failed for original uuid "
                f"{row['_uuid']} (status {response.status_code}): {response.text}"
            )

        time.sleep(pacing_seconds)

    current_run.log_info(
        f"{name}: done -- {success_count} succeeded, {error_count} failed out of "
        f"{len(to_restore)}"
    )


if __name__ == "__main__":
    upload_deleted_submissions()
