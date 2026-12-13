"""
NewsLetterz Digest Builder
Pairs curated tech stories (God Emperor Doom + Normal modes) with images and renders HTML.
"""

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from jinja2 import Environment, FileSystemLoader

from src.config import (
    GEMINI_IMAGE_MODEL,
    GEMINI_TEXT_MODEL,
    IMAGE_PROVIDER,
    TEMPLATES_DIR,
    TIMEZONE,
    logger,
)
from src.image_generator import GeneratedImage
from src.news_fetcher import TechDigest


@dataclass
class StoryCard:
    """View model passed into the Jinja2 HTML digest template."""

    index: int
    doom_headline: str
    doom_summary: str
    normal_headline: str
    normal_summary: str
    category: str
    source_name: str
    source_url: str
    image_src: str | None


def _humanize_model_name(model_id: str) -> str:
    """Turn a model ID like 'gemini-4-hydrogen' into 'Gemini 4 Hydrogen'."""
    return model_id.replace("-", " ").title()


def _humanize_image_provider(provider: str) -> str:
    """Return a clean human-readable label for the configured image provider."""
    labels = {
        "article_image": "Article Lead Images (Gemini SVG Backup)",
        "gemini_svg": f"{_humanize_model_name(GEMINI_TEXT_MODEL)} SVG",
        "pollinations": "Pollinations FLUX",
        "huggingface": "Hugging Face FLUX",
        "gemini": _humanize_model_name(GEMINI_IMAGE_MODEL),
    }
    return labels.get(provider.lower(), provider)


def build_digest_html(
    digest: TechDigest,
    images: list[GeneratedImage | None],
    date: datetime | None = None,
    use_cid: bool = True,
    image_provider: str | None = None,
) -> str:
    """
    Render the HTML digest email from curated dual-mode stories and images.

    Args:
        digest: Structured TechDigest containing 3 stories in Doom + Normal modes.
        images: List of GeneratedImage (or None) matching each story.
        date: Local datetime for the Amherst, MA header.
        use_cid: When True, sets img src to 'cid:<id>' for inline Gmail delivery;
            when False, sets img src to local filename for browser preview.
    """
    if date is None:
        date = datetime.now(ZoneInfo(TIMEZONE))

    cards: list[StoryCard] = []
    for idx, story in enumerate(digest.stories, start=1):
        img = images[idx - 1] if idx - 1 < len(images) else None
        if img is not None:
            image_src = f"cid:{img.cid}" if use_cid else img.filename
        else:
            image_src = None

        cards.append(
            StoryCard(
                index=idx,
                doom_headline=story.doom_headline,
                doom_summary=story.doom_summary,
                normal_headline=story.normal_headline,
                normal_summary=story.normal_summary,
                category=story.category,
                source_name=story.source_name,
                source_url=story.source_url,
                image_src=image_src,
            )
        )

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=True,
    )
    template = env.get_template("digest.html")

    html = template.render(
        date=date.strftime("%A, %B %d, %Y"),
        date_short=date.strftime("%B %d"),
        doom_greeting=digest.doom_greeting,
        normal_greeting=digest.normal_greeting,
        stories=cards,
        text_model_label=_humanize_model_name(GEMINI_TEXT_MODEL),
        image_model_label=_humanize_image_provider(image_provider or IMAGE_PROVIDER),
        timezone_name=TIMEZONE,
    )

    logger.info(
        f"Digest HTML rendered ({len(cards)} dual-mode stories, "
        f"{sum(1 for c in cards if c.image_src)} inline images)."
    )
    return html
