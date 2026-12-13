"""
NewsLetterz Gmail Authentication
Handles OAuth 2.0 flow and token management for the Gmail API.
"""

from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from src.config import CREDENTIALS_FILE, SCOPES, TOKEN_FILE, logger


def get_gmail_service(token_file: str | Path | None = None):
    """
    Authenticate with Gmail and return an authorized API service object.

    Uses cached token credentials when valid, refreshes expired tokens when a
    refresh token is present, and otherwise runs the local OAuth consent flow.
    """
    token_path = Path(token_file) if token_file else TOKEN_FILE
    creds = None

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
        logger.debug(f"Loaded cached credentials from {token_path.name}")

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            logger.info(f"Refreshing expired credentials for {token_path.name}...")
            try:
                creds.refresh(Request())
            except RefreshError as exc:
                logger.error(f"Failed to refresh credentials: {exc}")
                logger.error(
                    "If your Google Cloud OAuth app is in 'Testing' mode, refresh tokens expire "
                    "after 7 days. Set publishing status to 'In Production' and re-run setup_auth.py."
                )
                raise
        else:
            if not CREDENTIALS_FILE.exists():
                raise FileNotFoundError(
                    f"credentials.json not found at {CREDENTIALS_FILE}. "
                    "Download it from Google Cloud Console."
                )
            logger.info(f"Starting OAuth flow for {token_path.name} — a browser window will open...")
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES)
            creds = flow.run_local_server(port=0)

        with open(token_path, "w", encoding="utf-8") as token_handle:
            token_handle.write(creds.to_json())
        logger.info(f"Credentials saved to {token_path.name}")

    service = build("gmail", "v1", credentials=creds)
    logger.info("Gmail API service ready")
    return service
