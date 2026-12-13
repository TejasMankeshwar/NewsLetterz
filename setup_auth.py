#!/usr/bin/env python3
"""
NewsLetterz — One-Time Gmail OAuth Setup
Run locally once to authorize Gmail access and generate token.json.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.auth import get_gmail_service
from src.config import PROJECT_ROOT, logger, validate_config


def main() -> None:
    parser = argparse.ArgumentParser(description="NewsLetterz — Gmail OAuth Setup")
    parser.add_argument(
        "--token-file",
        type=str,
        default="token.json",
        help="Output filename or path for the OAuth token (default: token.json)",
    )
    args = parser.parse_args()

    token_path = Path(args.token_file)
    if not token_path.is_absolute():
        token_path = PROJECT_ROOT / token_path

    print("\n" + "=" * 60)
    print("  NewsLetterz — Gmail OAuth Setup")
    print("=" * 60)
    print(f"\nTarget token file: {token_path.name}")
    print("A browser window will open to authorize Gmail access.\n")

    validate_config(require_gmail=True)
    service = get_gmail_service(token_file=token_path)

    try:
        profile = service.users().getProfile(userId="me").execute()
        email = profile.get("emailAddress", "unknown")
        print(f"\nSuccessfully authenticated as: {email}")
        print(f"Token saved to: {token_path.name}")
        print("\nNext steps:")
        print("  1. Test locally: python -m src.main --dry-run")
        print("  2. Add credentials.json, token.json, and GEMINI_API_KEY to GitHub Secrets\n")
    except Exception as exc:
        logger.error(f"Authentication succeeded but verification failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
