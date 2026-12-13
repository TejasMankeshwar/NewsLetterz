"""
NewsLetterz — Main Entry Point
Orchestrates the daily morning Technology digest pipeline:
  1. Discover & summarize 3 tech stories via Gemini + Google Search Grounding
  2. Generate 3 bespoke illustrations via Gemini Nano Banana 3
  3. Render responsive HTML digest
  4. Deliver to Gmail with inline CID images (or save local preview in --dry-run)
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.auth import get_gmail_service
from src.config import GMAIL_ADDRESS, PREVIEW_DIR, TIMEZONE, TOKEN_FILE, logger, validate_config
from src.digest_builder import build_digest_html
from src.gmail_sender import send_digest, was_digest_sent_today
from src.image_generator import generate_digest_images
from src.news_fetcher import fetch_tech_news


def _save_dry_run_preview(html_content: str, images: list, preview_subdir: str | None = None) -> Path:
    """Write preview HTML and generated images locally so you can inspect in a browser."""
    target_dir = PREVIEW_DIR / preview_subdir if preview_subdir else PREVIEW_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for img in images:
        if img is None:
            continue
        (target_dir / img.filename).write_bytes(img.data)

    preview_html_path = target_dir / "digest.html"
    preview_html_path.write_text(html_content, encoding="utf-8")
    return preview_html_path


def run_pipeline(args: argparse.Namespace) -> bool:
    """Execute the end-to-end daily tech digest pipeline."""
    now = datetime.now(ZoneInfo(TIMEZONE))
    date_str = now.strftime("%B %d")

    service = None
    recipient = args.to or GMAIL_ADDRESS

    if not args.dry_run:
        service = get_gmail_service(token_file=args.token_file or TOKEN_FILE)
        try:
            profile = service.users().getProfile(userId="me").execute()
            auth_email = profile.get("emailAddress", "")
            logger.info(f"Authenticated Gmail Account: {auth_email}")
            if not recipient:
                recipient = auth_email
        except Exception as exc:
            logger.warning(f"Could not retrieve Gmail profile: {exc}")

        if not recipient:
            logger.error("No recipient email address found. Set GMAIL_ADDRESS or pass --to.")
            return False

        if not args.force and was_digest_sent_today(service, date_str):
            logger.info(
                f"Digest for {date_str} already sent to {recipient}. "
                "Skipping to avoid duplicates (use --force to override)."
            )
            return True

    # Step 1: Fetch 3 tech stories using Gemini + Google Search Grounding
    digest = fetch_tech_news(now=now, topics=args.topics)

    # Step 2: Retrieve article hero images (falling back to gemini_svg when missing)
    images = generate_digest_images(
        [story.image_prompt for story in digest.stories],
        provider=args.image_provider,
        article_urls=[story.source_url for story in digest.stories],
        rss_image_urls=[story.article_image_url for story in digest.stories],
    )

    # Step 3: Build HTML digest
    html_content = build_digest_html(
        digest=digest,
        images=images,
        date=now,
        use_cid=not args.dry_run,
        image_provider=args.image_provider,
    )

    # Step 4: Dry-run preview or send via Gmail
    if args.dry_run:
        preview_path = _save_dry_run_preview(
            html_content, images, preview_subdir=args.image_provider
        )
        print("\n" + "=" * 60)
        print(f"  NEWSLETTERZ DRY RUN — {now.strftime('%A, %B %d, %Y')} ({TIMEZONE})")
        print("=" * 60)
        print(f"\n[GOD EMPEROR DOOM EDITION]\n{digest.doom_greeting}\n")
        for idx, story in enumerate(digest.stories, start=1):
            img_obj = images[idx - 1]
            img_status = f"{img_obj.filename} ({img_obj.source_kind})" if img_obj else "NO IMAGE"
            print(f"  {idx}. [{story.category}] {story.doom_headline}")
            print(f"     {story.doom_summary}")
            print(f"     Source: {story.source_name} ({story.source_url})")
            print(f"     Image:  {img_status}\n")

        print("-" * 60)
        print(f"[NORMAL MODE]\n{digest.normal_greeting}\n")
        for idx, story in enumerate(digest.stories, start=1):
            print(f"  {idx}. [{story.category}] {story.normal_headline}")
            print(f"     {story.normal_summary}\n")
        print(f"Local browser preview saved to: {preview_path}")
        print("=" * 60 + "\n")
        return True

    result = send_digest(
        service=service,
        to=recipient,
        html_content=html_content,
        images=images,
        date_str=date_str,
    )
    return result is not None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NewsLetterz — Daily AI Tech Digest powered by Gemini",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python -m src.main --dry-run          # Generate stories + images and save preview/digest.html
  python -m src.main                    # Run live and email digest to GMAIL_ADDRESS
  python -m src.main --force            # Send even if today's digest was already sent
  python -m src.main --to you@gmail.com # Override recipient email
        """,
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Save local preview in preview/digest.html instead of sending an email",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Send digest even if one was already sent today",
    )
    parser.add_argument(
        "--to",
        type=str,
        default=None,
        help="Override recipient email address (defaults to GMAIL_ADDRESS or authenticated Gmail)",
    )
    parser.add_argument(
        "--token-file",
        type=str,
        default=None,
        help="Custom path to Gmail OAuth token JSON (defaults to token.json)",
    )
    parser.add_argument(
        "--topics",
        type=str,
        default=None,
        help="Override TECH_TOPICS focus areas for this run",
    )
    parser.add_argument(
        "--image-provider",
        type=str,
        choices=["article_image", "gemini_svg", "pollinations", "huggingface", "gemini"],
        default=None,
        help="Override IMAGE_PROVIDER (article_image, gemini_svg, pollinations, huggingface, or gemini)",
    )
    args = parser.parse_args()

    logger.info("=" * 50)
    logger.info("  NewsLetterz — Daily AI Tech Digest")
    logger.info("=" * 50)

    validate_config(require_gmail=not args.dry_run)

    try:
        ok = run_pipeline(args)
    except Exception as exc:
        logger.error(f"Unhandled error in NewsLetterz pipeline: {exc}", exc_info=True)
        sys.exit(1)

    if not ok:
        sys.exit(1)

    logger.info("NewsLetterz run completed successfully.")


if __name__ == "__main__":
    main()
