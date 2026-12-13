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


def normalize_hex_color(value: str, fallback: str) -> str:
    """Normalize a 6-digit hex color with leading '#'."""
    cleaned = (value or "").strip().lstrip("#")
    if len(cleaned) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in cleaned):
        return f"#{cleaned.upper()}"
    return fallback


def _relative_luminance(hex_color: str) -> float:
    """Compute perceptual sRGB brightness (0..255) for contrast selection."""
    cleaned = hex_color.lstrip("#")
    r, g, b = int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def pick_contrast_text(bg_hex: str, option_a: str, option_b: str) -> str:
    """Pick whichever of option_a / option_b contrasts strongest against bg_hex."""
    bg_lum = _relative_luminance(bg_hex)
    diff_a = abs(bg_lum - _relative_luminance(option_a))
    diff_b = abs(bg_lum - _relative_luminance(option_b))
    return option_a if diff_a >= diff_b else option_b


def build_theme_colors(
    primary: str,
    secondary: str,
    text: str,
    tertiary: str,
) -> dict[str, str]:
    """Build normalized theme dictionary including contrast-safe button text."""
    p = normalize_hex_color(primary, "#1C403B")
    s = normalize_hex_color(secondary, "#6BBD99")
    t = normalize_hex_color(text, "#F5EEDD")
    ter = normalize_hex_color(tertiary, "#255B3F")
    return {
        "primary": p,
        "secondary": s,
        "text": t,
        "tertiary": ter,
        "button_text": pick_contrast_text(ter, t, p),
    }


THEME_COLORS = build_theme_colors(
    primary=os.getenv("THEME_PRIMARY", "#1C403B"),
    secondary=os.getenv("THEME_SECONDARY", "#6BBD99"),
    text=os.getenv("THEME_TEXT", "#F5EEDD"),
    tertiary=os.getenv("THEME_TERTIARY", "#255B3F"),
)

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
