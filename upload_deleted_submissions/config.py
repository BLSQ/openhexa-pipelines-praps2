from urllib.parse import urlparse

from openhexa.sdk import workspace

# Kobo Connector Instance
connection = workspace.custom_connection("kobo_api")
kobo_connector = {
    "url": connection.url,
    "token": connection.token,
}

# The OpenRosa /submission endpoint is served by the legacy KoBoCAT backend, on its own
# "kc." subdomain -- not by "kf." (the KPI/API frontend our connection's url points to).
# Confirmed live: kf.kobotoolbox.org/submission -> 404, kc.kobotoolbox.org/submission ->
# 405 (GET not allowed, i.e. the route exists and expects POST).
_parsed = urlparse(connection.url)
_kc_netloc = _parsed.netloc.replace("kf.", "kc.", 1)
SUBMISSION_URL = f"{_parsed.scheme}://{_kc_netloc}/submission"

# The 3 forms affected by the 2026-11-06 praps_mali deletion incident, each with its
# pre-deletion parquet backup (captured in the 20261106_070341 OpenHexa dataset version,
# hours before the deletion) dropped into deleted_submissions/ for this one-off recovery.
SURVEYS = {
    "activites_generatrices_de_revenus": (
        "aAv4xBADqLzQw5h9fNDRts",
        "activites_generatrices_de_revenus_20261106.parquet",
    ),
    "sous_projets_innovants": (
        "aPMh3Q2LRKZQ3uxT4cBK2s",
        "sous_projets_innovants_20261106.parquet",
    ),
    "fourrage_cultive": (
        "aG7DZmn6TK6SR6eyD2f3bj",
        "fourrage_cultive_20261106.parquet",
    ),
}
