from openhexa.sdk import workspace

connection = workspace.custom_connection("kobo_api")

KOBO_BASE_URL = connection.url.rstrip("/")
if KOBO_BASE_URL.endswith("/api/v2"):
    KOBO_BASE_URL = KOBO_BASE_URL[: -len("/api/v2")]
API_TOKEN = connection.token
FORM_ID = "aRZ43wRerX8pCdo4XrKw4n"
HEADERS = {"Authorization": f"Token {API_TOKEN}"}
