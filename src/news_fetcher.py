"""
NewsLetterz Tech News Fetcher
Supports two modes:
  - 'rss' (Free Tier compatible): Fetches live Technology articles from public RSS/Atom
    feeds and curates/summarizes 3 stories in both God Emperor Doom and Normal modes
    using Gemini 4 Hydrogen structured output.
  - 'google_search' (Paid Tier): Uses Gemini 4 Hydrogen with Google Search Grounding.
"""

import html
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx2
from google import genai
from pydantic import BaseModel, Field

from src.config import (
    GEMINI_FALLBACK_TEXT_MODEL,
    GEMINI_TEXT_MODEL,
    NEWS_SOURCE_MODE,
    RSS_FEEDS,
    TECH_TOPICS,
    TIMEZONE,
    logger,
)
from src.gemini_utils import call_with_model_fallback, make_gemini_client

MAX_ARTICLES_PER_FEED = 8
MAX_PROMPT_ARTICLES = 28
SNIPPET_MAX_CHARS = 360

MEDIA_NS = "{http://search.yahoo.com/mrss/}"
CONTENT_NS = "{http://purl.org/rss/1.0/modules/content/}"


class TechStory(BaseModel):
    """A single curated technology news story in both Doom and Normal voices."""

    doom_headline: str = Field(
        description=(
            "Theatrical, regal headline written in the voice of God Emperor Doom "
            "(referring to Doom in the third person or addressing mortals/Battleworld)."
        )
    )
    doom_summary: str = Field(
        description=(
            "One short, vivid paragraph (3-4 sentences, ~65-100 words) delivering the exact "
            "facts of the story as God Emperor Doom addressing a citizen of Battleworld—imperious, "
            "witty, and commanding, while staying 100% accurate to the real facts."
        )
    )
    normal_headline: str = Field(
        description="Crisp, clear, straightforward editorial headline for Normal Mode."
    )
    normal_summary: str = Field(
        description=(
            "One short, clear paragraph (3-4 sentences, ~60-95 words) explaining what happened "
            "and why it matters in Normal Mode. Add a light, dry touch of humor ONLY if directly "
            "applicable and natural; otherwise skip humor completely."
        )
    )
    category: str = Field(
        description=(
            "Short 1-2 word tech category badge, e.g. 'AI', 'Hardware', "
            "'Software', 'Cybersecurity', 'Startups', 'Cloud', 'Robotics'."
        )
    )
    source_name: str = Field(
        description="Name of the primary news publisher (e.g., 'The Verge', 'Ars Technica', 'TechCrunch')."
    )
    source_url: str = Field(
        description="Direct HTTPS URL to the primary article or official announcement."
    )
    image_prompt: str = Field(
        description=(
            "Detailed editorial illustration prompt describing a clean, modern visual "
            "metaphor or scene representing this story (used as fallback if no article image "
            "is available). Must specify NO text, NO words, NO letters, and NO logos."
        )
    )
    article_image_url: str = Field(
        default="",
        description="Optional lead image URL extracted from the source RSS feed (leave empty if unknown).",
    )


class TechDigest(BaseModel):
    """Structured daily digest containing 3 Technology stories in Doom & Normal modes."""

    doom_greeting: str = Field(
        description="One regal, theatrical morning decree from God Emperor Doom introducing today's 3 tech briefings."
    )
    normal_greeting: str = Field(
        description="One concise, plain-English sentence summarizing today's overall tech news theme."
    )
    stories: list[TechStory] = Field(
        min_length=3,
        max_length=3,
        description="Exactly 3 distinct, major Technology news stories.",
    )


@dataclass
class FeedArticle:
    """Raw article metadata parsed from an RSS or Atom feed."""

    title: str
    url: str
    source_name: str
    published: str
    snippet: str
    image_url: str = ""


def _strip_html(raw: str) -> str:
    """Remove HTML tags and collapse whitespace."""
    unescaped = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", text).strip()


def _extract_first_img_src(raw_html: str) -> str:
    """Extract first HTTP image src from an HTML snippet."""
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    match = re.search(r'<img[^>]+src=["\'](https?://[^"\']+)["\']', unescaped, re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _extract_rss_item_image(item: ET.Element, raw_desc: str, raw_encoded: str) -> str:
    """Extract lead image URL from RSS media tags, enclosures, or inline HTML."""
    for tag in (f"{MEDIA_NS}content", f"{MEDIA_NS}thumbnail"):
        for el in item.findall(tag):
            url = (el.attrib.get("url") or "").strip()
            medium = (el.attrib.get("medium") or "").lower()
            mime = (el.attrib.get("type") or "").lower()
            if url.startswith("http") and (not mime or mime.startswith("image/")) and (not medium or medium == "image"):
                return url

    for enc in item.findall("enclosure"):
        url = (enc.attrib.get("url") or "").strip()
        mime = (enc.attrib.get("type") or "").lower()
        if url.startswith("http") and mime.startswith("image/"):
            return url

    return _extract_first_img_src(raw_encoded) or _extract_first_img_src(raw_desc)


def _source_label_from_url(feed_url: str) -> str:
    host = urlparse(feed_url).netloc.lower()
    if "arstechnica" in host:
        return "Ars Technica"
    if "techcrunch" in host:
        return "TechCrunch"
    if "theverge" in host:
        return "The Verge"
    if "hnrss" in host:
        return "Hacker News"
    if "wired" in host:
        return "Wired"
    return host.replace("www.", "") or "Tech News"


def parse_feed_xml(xml_text: str, feed_url: str, limit: int = MAX_ARTICLES_PER_FEED) -> list[FeedArticle]:
    """Parse RSS 2.0 or Atom XML into FeedArticle entries."""
    root = ET.fromstring(xml_text)
    source_fallback = _source_label_from_url(feed_url)
    articles: list[FeedArticle] = []

    # RSS 2.0: <rss><channel><item>
    channel = root.find("channel")
    if channel is not None:
        channel_title = (channel.findtext("title") or "").strip() or source_fallback
        for item in channel.findall("item")[:limit]:
            title = _strip_html(item.findtext("title") or "")
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            raw_desc = item.findtext("description") or ""
            raw_encoded = item.findtext(f"{CONTENT_NS}encoded") or ""
            desc = _strip_html(raw_desc)[:SNIPPET_MAX_CHARS]
            image_url = _extract_rss_item_image(item, raw_desc, raw_encoded)
            if title and link.startswith("http"):
                articles.append(
                    FeedArticle(
                        title=title,
                        url=link,
                        source_name=channel_title,
                        published=pub_date,
                        snippet=desc,
                        image_url=image_url,
                    )
                )
        return articles

    # Atom: <feed xmlns="http://www.w3.org/2005/Atom"><entry>
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0] + "}"
    feed_title = (root.findtext(f"{ns}title") or "").strip() or source_fallback

    for entry in root.findall(f"{ns}entry")[:limit]:
        title = _strip_html(entry.findtext(f"{ns}title") or "")
        link = ""
        image_url = ""
        for link_el in entry.findall(f"{ns}link"):
            rel = link_el.attrib.get("rel", "alternate")
            href = (link_el.attrib.get("href") or "").strip()
            ltype = (link_el.attrib.get("type") or "").lower()
            if rel == "enclosure" and ltype.startswith("image/") and href.startswith("http") and not image_url:
                image_url = href
            elif rel == "alternate" and href.startswith("http"):
                link = href
            elif not link and href.startswith("http"):
                link = href
        pub_date = (
            entry.findtext(f"{ns}published") or entry.findtext(f"{ns}updated") or ""
        ).strip()
        raw_summary = entry.findtext(f"{ns}summary") or ""
        raw_content = entry.findtext(f"{ns}content") or ""
        snippet = _strip_html(raw_summary or raw_content)[:SNIPPET_MAX_CHARS]
        if not image_url:
            image_url = _extract_rss_item_image(entry, raw_summary, raw_content)
        if title and link:
            articles.append(
                FeedArticle(
                    title=title,
                    url=link,
                    source_name=feed_title,
                    published=pub_date,
                    snippet=snippet,
                    image_url=image_url,
                )
            )
    return articles


def fetch_rss_articles(feed_urls: list[str] | None = None) -> list[FeedArticle]:
    """Fetch recent technology articles across configured RSS/Atom feeds."""
    urls = feed_urls or RSS_FEEDS
    collected: list[FeedArticle] = []
    seen_urls: set[str] = set()

    with httpx2.Client(timeout=15.0, follow_redirects=True) as http:
        for feed_url in urls:
            try:
                resp = http.get(
                    feed_url,
                    headers={"User-Agent": "NewsLetterz/1.0 (+https://github.com)"},
                )
                resp.raise_for_status()
                items = parse_feed_xml(resp.text, feed_url)
                for art in items:
                    if art.url not in seen_urls:
                        seen_urls.add(art.url)
                        collected.append(art)
                logger.info(f"Fetched {len(items)} articles from {feed_url}")
            except Exception as exc:
                logger.warning(f"Failed to fetch feed {feed_url}: {exc}")

    return collected[:MAX_PROMPT_ARTICLES]


def _extract_grounding_citations(interaction) -> list[dict[str, str]]:
    """Collect grounded URL citations from Gemini Search steps/annotations."""
    citations: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for block in getattr(step, "content", None) or []:
            if getattr(block, "type", None) != "text":
                continue
            for annotation in getattr(block, "annotations", None) or []:
                if getattr(annotation, "type", None) == "url_citation":
                    url = (getattr(annotation, "url", None) or "").strip()
                    title = (getattr(annotation, "title", None) or "").strip()
                    if url.startswith("http") and url not in seen_urls:
                        seen_urls.add(url)
                        citations.append({"url": url, "title": title})
    return citations


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def _parse_digest_json(raw_text: str) -> TechDigest:
    """Parse and validate TechDigest JSON, stripping markdown fences if present."""
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    return TechDigest.model_validate_json(cleaned)


def _dual_voice_instructions(topics_str: str) -> str:
    return f"""\
Requirements:
1. Pick 3 distinct Technology stories from different sub-topics ({topics_str}) when possible.
2. Write TWO versions of each story—strictly grounded in the real facts (never invent facts):
   - **God Emperor Doom Edition (`doom_headline`, `doom_summary`, `doom_greeting`):**
     Written in the theatrical, imperious, regal voice of Victor Von Doom as God Emperor of \
Battleworld addressing a mortal citizen. Refer to Doom in the third person ("Doom observes...", \
"Doom decrees..."), roast the follies of mortal labs/hackers with supreme intellect and dry \
grandeur, yet still convey every key real fact clearly in 1 short paragraph (3-4 sentences, ~65-100 words).
   - **Normal Mode (`normal_headline`, `normal_summary`, `normal_greeting`):**
     Crisp, clear, plain-English morning briefing (3-4 sentences, ~60-95 words). Add a touch of \
light humor ONLY if directly applicable and natural; otherwise skip humor completely.
3. Preserve the exact `source_name` and `source_url` from the selected article.
4. Write an `image_prompt` for each story (used as fallback illustration if the article lacks a hero image): \
a vivid editorial illustration concept visually representing the story, with NO text, words, letters, or logos.
"""


def _fetch_via_rss(
    now: datetime,
    topics_str: str,
    api_client: genai.Client,
    feed_urls: list[str] | None = None,
) -> TechDigest:
    """Free-Tier compatible path: fetch live RSS feeds and curate with Gemini 4 Hydrogen."""
    articles = fetch_rss_articles(feed_urls)
    if len(articles) < 3:
        raise RuntimeError(
            f"Only fetched {len(articles)} tech articles from RSS feeds; need at least 3."
        )

    article_lines = []
    image_by_url = {art.url: art.image_url for art in articles if art.image_url}
    for idx, art in enumerate(articles, start=1):
        article_lines.append(
            f"[{idx}] Title: {art.title}\n"
            f"    Source: {art.source_name}\n"
            f"    URL: {art.url}\n"
            f"    Published: {art.published or 'Recent'}\n"
            f"    Snippet: {art.snippet or 'N/A'}"
        )

    date_label = now.strftime("%A, %B %d, %Y")
    prompt = f"""\
Today is {date_label} (Amherst, Massachusetts / Eastern Time).

Below are today's latest Technology articles from tech publications. Select the 3 most \
significant, interesting, and distinct stories.

{_dual_voice_instructions(topics_str)}

Candidate Articles:
{chr(10).join(article_lines)}
"""

    logger.info(f"Curating top 3 stories from {len(articles)} RSS articles via {GEMINI_TEXT_MODEL}...")
    interaction = call_with_model_fallback(
        [GEMINI_TEXT_MODEL, GEMINI_FALLBACK_TEXT_MODEL],
        lambda m: api_client.interactions.create(
            model=m,
            input=prompt,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": TechDigest.model_json_schema(),
            },
        ),
        label="RSS tech news curation",
    )
    digest = _parse_digest_json(interaction.output_text or "")
    for story in digest.stories:
        if not story.article_image_url:
            story.article_image_url = image_by_url.get(story.source_url, "")
    return digest


def _fetch_via_google_search(
    now: datetime,
    topics_str: str,
    api_client: genai.Client,
) -> TechDigest:
    """Paid-Tier path: discover and summarize 3 stories via Gemini Google Search Grounding."""
    date_label = now.strftime("%A, %B %d, %Y")
    prompt = f"""\
Today is {date_label} (Amherst, Massachusetts / Eastern Time).

Use Google Search to find the 3 most significant, interesting, and distinct news stories \
in the Technology field published in the last 24 hours.

{_dual_voice_instructions(topics_str)}
Cite a real source name and real article URL discovered from your Google Search results.
"""

    logger.info(f"Fetching top 3 tech stories using {GEMINI_TEXT_MODEL} + Google Search...")
    interaction = call_with_model_fallback(
        [GEMINI_TEXT_MODEL, GEMINI_FALLBACK_TEXT_MODEL],
        lambda m: api_client.interactions.create(
            model=m,
            input=prompt,
            tools=[{"type": "google_search"}],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": TechDigest.model_json_schema(),
            },
        ),
        label="Grounded structured news fetch",
    )
    citations = _extract_grounding_citations(interaction)
    digest = _parse_digest_json(interaction.output_text or "")

    for idx, story in enumerate(digest.stories):
        if not _is_valid_http_url(story.source_url) and idx < len(citations):
            story.source_url = citations[idx]["url"]
            if not story.source_name and citations[idx]["title"]:
                story.source_name = citations[idx]["title"]

    return digest


def fetch_tech_news(
    now: datetime | None = None,
    topics: str | None = None,
    client: genai.Client | None = None,
    mode: str | None = None,
    feed_urls: list[str] | None = None,
) -> TechDigest:
    """Discover and summarize 3 daily Technology news stories in Doom & Normal voices."""
    if now is None:
        now = datetime.now(ZoneInfo(TIMEZONE))
    topics_str = topics or TECH_TOPICS
    source_mode = (mode or NEWS_SOURCE_MODE).lower()
    api_client = client or make_gemini_client()

    if source_mode == "google_search":
        digest = _fetch_via_google_search(now, topics_str, api_client)
    else:
        digest = _fetch_via_rss(now, topics_str, api_client, feed_urls=feed_urls)

    logger.info(f"Curated {len(digest.stories)} tech stories (mode={source_mode}).")
    return digest
