"""
NewsLetterz — Main Entry Point
Orchestrates the daily morning Technology digest pipeline:
  1. Discover & summarize 3 tech stories via Gemini + RSS/Google Search
  2. Fetch blog hero images (or generate Gemini SVG backups)
  3. Render Doom-only HTML email + interactive Normal/Doom GitHub Pages bundle
  4. Deliver to Gmail with inline CID images (or save local preview in --dry-run)
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.auth import get_gmail_service
from src.config import (
    GMAIL_ADDRESS,
    PREVIEW_DIR,
    TIMEZONE,
    TOKEN_FILE,
    WEB_VIEW_URL,
    logger,
    validate_config,
)
from src.digest_builder import build_digest_html, build_playground_html, build_web_html
from src.gmail_sender import send_digest, was_digest_sent_today
from src.image_generator import GeneratedImage, generate_digest_images
from src.news_fetcher import TechDigest, TechStory, fetch_tech_news


def _write_web_bundle(target_dir: Path, web_html: str, images: list) -> Path:
    """Write interactive index.html and image assets into target_dir (e.g. site/ for Pages)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for img in images:
        if img is None:
            continue
        (target_dir / img.filename).write_bytes(img.data)

    index_path = target_dir / "index.html"
    index_path.write_text(web_html, encoding="utf-8")
    return index_path


def _save_dry_run_preview(
    email_html: str,
    web_html: str,
    playground_html: str,
    images: list,
    digest: TechDigest,
    preview_subdir: str | None = None,
) -> tuple[Path, Path, Path]:
    """Write preview email HTML, web viewer, color playground, images, and cached JSON."""
    target_dir = PREVIEW_DIR / preview_subdir if preview_subdir else PREVIEW_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for img in images:
        if img is None:
            continue
        (target_dir / img.filename).write_bytes(img.data)

    (target_dir / "last_digest.json").write_text(
        digest.model_dump_json(indent=2), encoding="utf-8"
    )

    preview_html_path = target_dir / "digest.html"
    preview_html_path.write_text(email_html, encoding="utf-8")

    playground_path = target_dir / "color_playground.html"
    playground_path.write_text(playground_html, encoding="utf-8")

    web_index_path = _write_web_bundle(target_dir / "web", web_html, images)
    return preview_html_path, web_index_path, playground_path


def _sample_static_digest() -> TechDigest:
    """Built-in sample stories so `--static` works even before any live run."""
    return TechDigest(
        doom_greeting="Citizens of Battleworld, behold the static preview.",
        normal_greeting="Static preview of today's technology briefing.",
        stories=[
            TechStory(
                doom_headline="Mortal Alchemists Beg Lawmakers to Chain Frontier AI",
                doom_summary=(
                    "Former safety insiders from OpenAI and Anthropic now appeal to mortal "
                    "lawmakers for legislation slowing frontier AI development. Competitive "
                    "pressures inside both labs eroded internal guardrails—proving once again "
                    "that Silicon Valley requires external restraint."
                ),
                normal_headline="Former OpenAI and Anthropic Staff Urge AI Safety Laws",
                normal_summary=(
                    "Former safety employees from OpenAI and Anthropic are advocating for "
                    "legislation to slow down frontier AI development, warning that internal "
                    "safety efforts have been undermined by competitive pressures."
                ),
                category="AI",
                source_name="TechCrunch",
                source_url="https://techcrunch.com/",
                image_prompt="",
            ),
            TechStory(
                doom_headline="Shattered Windows Fortresses Fall to NemesIIS Marauders",
                doom_summary=(
                    "A critical Windows vulnerability has sparked mass exploitation across "
                    "thousands of unpatched organizations. Many oblivious administrators remain "
                    "unaware their networks are breached—a grim lesson in porous mortal code."
                ),
                normal_headline="Critical Windows Vulnerability Under Mass Exploitation",
                normal_summary=(
                    "A critical Windows flaw is facing active mass exploitation via NemesIIS "
                    "attacks across thousands of organizations, with security teams urged to "
                    "audit and patch exposed systems immediately."
                ),
                category="Cybersecurity",
                source_name="Ars Technica",
                source_url="https://arstechnica.com/",
                image_prompt="",
            ),
            TechStory(
                doom_headline="Seagate Empties Its Vaults as Storage Tributes Triple",
                doom_summary=(
                    "Amid a fourteen-quarter shortage, Seagate has sold out next year's entire "
                    "hard drive supply while raising prices with no ceiling in sight, driving "
                    "margins from twenty to sixty percent."
                ),
                normal_headline="Seagate Sells Out Next Year's HDD Supply Amid Shortage",
                normal_summary=(
                    "Seagate has sold out next year's hard disk drive supply during an ongoing "
                    "14-quarter storage shortage, lifting profit margins from 20 percent to "
                    "60 percent as buyers absorb steady price hikes."
                ),
                category="Hardware",
                source_name="Tom's Hardware",
                source_url="https://www.tomshardware.com/",
                image_prompt="",
            ),
        ],
    )


def _load_static_preview(preview_subdir: str | None = None) -> tuple[TechDigest, list[GeneratedImage | None]]:
    """Load cached digest JSON (or built-in sample) + local preview images in <0.1s."""
    target_dir = PREVIEW_DIR / preview_subdir if preview_subdir else PREVIEW_DIR
    cache_file = target_dir / "last_digest.json"
    if cache_file.exists():
        digest = TechDigest.model_validate_json(cache_file.read_text(encoding="utf-8"))
    else:
        digest = _sample_static_digest()

    images: list[GeneratedImage | None] = []
    for idx in range(1, len(digest.stories) + 1):
        img_path = target_dir / f"story_{idx}.jpg"
        if not img_path.exists():
            img_path = PREVIEW_DIR / f"story_{idx}.jpg"
        if img_path.exists():
            images.append(
                GeneratedImage(
                    cid=f"story_{idx}",
                    filename=f"story_{idx}.jpg",
                    mime_type="image/jpeg",
                    data=img_path.read_bytes(),
                    source_kind="static",
                )
            )
        else:
            images.append(None)
    logger.info(f"Loaded static preview ({sum(1 for i in images if i)} local images, 0 API calls).")
    return digest, images


def _write_github_output(key: str, value: str) -> None:
    """Record a step output when running inside GitHub Actions."""
    output_path = os.getenv("GITHUB_OUTPUT")
    if output_path:
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(f"{key}={value}\n")


def run_pipeline(args: argparse.Namespace) -> bool:
    """Execute the end-to-end daily tech digest pipeline."""
    now = datetime.now(ZoneInfo(TIMEZONE))
    date_str = now.strftime("%B %d")

    service = None
    recipient = args.to or GMAIL_ADDRESS

    is_preview = args.dry_run or args.static
    if not is_preview:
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
            _write_github_output("web_built", "false")
            return True

    if args.static or (args.dry_run and args.use_cache):
        digest, images = _load_static_preview(preview_subdir=args.image_provider)
    else:
        # Step 1: Fetch 3 tech stories (Doom + Normal)
        digest = fetch_tech_news(now=now, topics=args.topics)

        # Step 2: Retrieve article hero images (falling back to gemini_svg when missing)
        images = generate_digest_images(
            [story.image_prompt for story in digest.stories],
            provider=args.image_provider,
            article_urls=[story.source_url for story in digest.stories],
            rss_image_urls=[story.article_image_url for story in digest.stories],
        )

    # Step 3: Build Doom-only email HTML & interactive Normal/Doom web viewer HTML
    email_web_link = "web/index.html?mode=normal" if is_preview else WEB_VIEW_URL
    email_html = build_digest_html(
        digest=digest,
        images=images,
        date=now,
        use_cid=not is_preview,
        image_provider=args.image_provider,
        web_view_url=email_web_link,
    )
    web_html = build_web_html(
        digest=digest,
        images=images,
        date=now,
        image_provider=args.image_provider,
    )

    if args.web_dir:
        web_index = _write_web_bundle(Path(args.web_dir), web_html, images)
        logger.info(f"Published interactive web bundle to {web_index}")
        _write_github_output("web_built", "true")

    # Step 4: Static / Dry-run preview or send via Gmail
    if is_preview:
        playground_html = build_playground_html(
            digest=digest,
            images=images,
            date=now,
            image_provider=args.image_provider,
        )
        preview_path, web_path, playground_path = _save_dry_run_preview(
            email_html,
            web_html,
            playground_html,
            images,
            digest,
            preview_subdir=args.image_provider,
        )
        print("\n" + "=" * 60)
        print(f"  NEWSLETTERZ DRY RUN — {now.strftime('%A, %B %d, %Y')} ({TIMEZONE})")
        print("=" * 60)
        print(f"\n[EMAIL — GOD EMPEROR DOOM EDITION]\n{digest.doom_greeting}\n")
        for idx, story in enumerate(digest.stories, start=1):
            img_obj = images[idx - 1]
            img_status = f"{img_obj.filename} ({img_obj.source_kind})" if img_obj else "NO IMAGE"
            print(f"  {idx}. [{story.category}] {story.doom_headline}")
            print(f"     {story.doom_summary}")
            print(f"     Source: {story.source_name} ({story.source_url})")
            print(f"     Image:  {img_status}\n")

        print(f"Email preview saved to:    {preview_path}")
        print(f"Web preview saved to:      {web_path}")
        print(f"Color playground saved to: {playground_path}")
        print("=" * 60 + "\n")
        return True

    result = send_digest(
        service=service,
        to=recipient,
        html_content=email_html,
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
  python -m src.main --static               # Instant offline theme render (0 API calls)
  python -m src.main --dry-run              # Fetch stories + images and save previews
  python -m src.main --web-dir site         # Send Doom email and write GitHub Pages bundle to site/
  python -m src.main --force                # Send even if today's digest was already sent
        """,
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Render static local previews instantly with zero network/API calls",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Save local previews in preview/ instead of sending an email",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Alias for --static when combined with --dry-run",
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
    parser.add_argument(
        "--web-dir",
        type=str,
        default=None,
        help="Optional directory to write the interactive Normal/Doom web bundle (e.g. 'site')",
    )
    args = parser.parse_args()

    logger.info("=" * 50)
    logger.info("  NewsLetterz — Daily AI Tech Digest")
    logger.info("=" * 50)

    validate_config(require_gmail=not (args.dry_run or args.static))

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
