"""
NewsLetterz Configuration
Loads environment variables and defines project-wide constants.
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_FILE = PROJECT_ROOT / "credentials.json"
TOKEN_FILE = PROJECT_ROOT / "token.json"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
PREVIEW_DIR = PROJECT_ROOT / "preview"

# ── Load .env ──────────────────────────────────────────────────────────────
load_dotenv(PROJECT_ROOT / ".env")

# ── Required / Core Settings ───────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS", "").strip()
GEMINI_TEXT_MODEL = os.getenv("GEMINI_TEXT_MODEL", "gemini-4-hydrogen").strip()
GEMINI_FALLBACK_TEXT_MODEL = os.getenv(
    "GEMINI_FALLBACK_TEXT_MODEL", "gemini-3.5-flash-lite"
).strip()
GEMINI_IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1").strip()
IMAGE_PROVIDER = os.getenv("IMAGE_PROVIDER", "article_image").strip().lower()
POLLINATIONS_API_KEY = os.getenv("POLLINATIONS_API_KEY", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
NEWS_SOURCE_MODE = os.getenv("NEWS_SOURCE_MODE", "rss").strip().lower()

DEFAULT_RSS_FEEDS = (
    "https://feeds.arstechnica.com/arstechnica/technology-lab,"
    "https://techcrunch.com/feed/,"
    "https://www.theverge.com/rss/index.xml,"
    "https://hnrss.org/frontpage"
)
RSS_FEEDS = [
    u.strip()
    for u in os.getenv("RSS_FEEDS", DEFAULT_RSS_FEEDS).split(",")
    if u.strip()
]

# ── Digest Settings ────────────────────────────────────────────────────────
TIMEZONE = os.getenv("TIMEZONE", "America/New_York").strip()
TECH_TOPICS = os.getenv(
    "TECH_TOPICS",
    "AI, software, hardware, startups, cybersecurity, cloud, robotics",
).strip()
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
SUBJECT_PREFIX = "Daily Tech Digest"
WEB_VIEW_URL = os.getenv(
    "WEB_VIEW_URL",
    "https://tejasmankeshwar.github.io/NewsLetterz/?mode=normal",
).strip()

# ── Gmail API Scopes ───────────────────────────────────────────────────────
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
]

# ── Logging Setup ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("newsletterz")


def validate_config(require_gmail: bool = True) -> None:
    """Verify that required configuration is present for the current run mode."""
    errors = []
    if not GEMINI_API_KEY:
        errors.append("GEMINI_API_KEY is not set in .env or environment")

    if require_gmail:
        if not CREDENTIALS_FILE.exists():
            errors.append(
                f"credentials.json not found at {CREDENTIALS_FILE}\n"
                "  -> Download OAuth client credentials from Google Cloud Console"
            )

    if errors:
        for err in errors:
            logger.error(f"Configuration error: {err}")
        sys.exit(1)

    logger.info("Configuration validated successfully")
