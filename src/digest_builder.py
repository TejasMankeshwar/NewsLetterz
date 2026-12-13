"""
NewsLetterz Digest Builder
Pairs curated tech stories with images and renders:
  - Doom-only HTML email (with external Normal Mode link)
  - Interactive GitHub Pages web viewer (Normal <-> Doom toggle)
  - Live Color Playground HTML for instant hex code experimentation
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
    THEME_COLORS,
    TIMEZONE,
    WEB_VIEW_URL,
    build_theme_colors,
    logger,
)
from src.image_generator import GeneratedImage
from src.news_fetcher import TechDigest


@dataclass
class StoryCard:
    """View model passed into the Jinja2 HTML templates."""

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


def _build_cards(
    digest: TechDigest,
    images: list[GeneratedImage | None],
    use_cid: bool,
) -> list[StoryCard]:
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
    return cards


def _render_template(
    template_name: str,
    digest: TechDigest,
    images: list[GeneratedImage | None],
    date: datetime | None,
    use_cid: bool,
    image_provider: str | None,
    web_view_url: str | None = None,
    colors: dict[str, str] | None = None,
) -> str:
    if date is None:
        date = datetime.now(ZoneInfo(TIMEZONE))

    cards = _build_cards(digest, images, use_cid=use_cid)
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=True,
    )
    template = env.get_template(template_name)

    resolved_colors = THEME_COLORS
    if colors is not None:
        resolved_colors = build_theme_colors(
            primary=colors.get("primary", THEME_COLORS["primary"]),
            secondary=colors.get("secondary", THEME_COLORS["secondary"]),
            text=colors.get("text", THEME_COLORS["text"]),
            tertiary=colors.get("tertiary", THEME_COLORS["tertiary"]),
        )

    return template.render(
        date=date.strftime("%A, %B %d, %Y"),
        date_short=date.strftime("%B %d"),
        doom_greeting=digest.doom_greeting,
        normal_greeting=digest.normal_greeting,
        stories=cards,
        text_model_label=_humanize_model_name(GEMINI_TEXT_MODEL),
        image_model_label=_humanize_image_provider(image_provider or IMAGE_PROVIDER),
        timezone_name=TIMEZONE,
        web_view_url=WEB_VIEW_URL if web_view_url is None else web_view_url,
        colors=resolved_colors,
    )


def build_digest_html(
    digest: TechDigest,
    images: list[GeneratedImage | None],
    date: datetime | None = None,
    use_cid: bool = True,
    image_provider: str | None = None,
    web_view_url: str | None = None,
    colors: dict[str, str] | None = None,
) -> str:
    """Render the God Emperor Doom-only HTML email with a Normal Mode web link."""
    html = _render_template(
        template_name="digest.html",
        digest=digest,
        images=images,
        date=date,
        use_cid=use_cid,
        image_provider=image_provider,
        web_view_url=web_view_url,
        colors=colors,
    )
    logger.info(
        f"Email HTML rendered (Doom-only, {len(digest.stories)} stories, "
        f"{sum(1 for i in images if i is not None)} inline images)."
    )
    return html


def build_web_html(
    digest: TechDigest,
    images: list[GeneratedImage | None],
    date: datetime | None = None,
    image_provider: str | None = None,
    colors: dict[str, str] | None = None,
) -> str:
    """Render the interactive GitHub Pages HTML page with Normal <-> Doom mode toggle."""
    html = _render_template(
        template_name="web.html",
        digest=digest,
        images=images,
        date=date,
        use_cid=False,
        image_provider=image_provider,
        colors=colors,
    )
    logger.info("Interactive web viewer HTML rendered.")
    return html


def build_playground_html(
    digest: TechDigest,
    images: list[GeneratedImage | None],
    date: datetime | None = None,
    image_provider: str | None = None,
    colors: dict[str, str] | None = None,
) -> str:
    """Render a standalone browser color-playground preview for instant hex tweaking."""
    html = _render_template(
        template_name="color_playground.html",
        digest=digest,
        images=images,
        date=date,
        use_cid=False,
        image_provider=image_provider,
        colors=colors,
    )
    logger.info("Interactive color playground HTML rendered.")
    return html
