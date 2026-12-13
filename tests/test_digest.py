"""Unit tests for NewsLetterz core pipeline components."""

import base64
import io
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from PIL import Image

from src.config import build_theme_colors, normalize_hex_color
from src.digest_builder import build_digest_html, build_playground_html, build_web_html
from src.gemini_utils import call_with_model_fallback
from src.gmail_sender import build_mime_message, was_digest_sent_today
from src.image_generator import (
    EMAIL_IMAGE_WIDTH,
    GeneratedImage,
    _extract_image_bytes,
    extract_meta_image_urls,
    extract_svg_markup,
    generate_digest_images,
    optimize_image_for_email,
    render_svg_to_png,
)
from src.news_fetcher import (
    FeedArticle,
    TechDigest,
    TechStory,
    _extract_grounding_citations,
    _parse_digest_json,
    fetch_tech_news,
    parse_feed_xml,
)


def _sample_digest() -> TechDigest:
    return TechDigest(
        doom_greeting="Citizens of Battleworld, hear Doom's morning decree on mortal technology.",
        normal_greeting="AI chips, passkey sync, and WebAssembly compilers lead today's tech briefing.",
        stories=[
            TechStory(
                doom_headline="Mortal Silicon Architects Finally Approach Acceptable Speeds",
                doom_summary=(
                    "Optical interconnects now shave 35% off data center rack power draw—a modest "
                    "step that Doom perfected in Latveria years ago. Still, inference clusters gain "
                    "noticeably lower latency under sustained load."
                ),
                normal_headline="Next-Gen Inference Chips Cut Data Center Power Use",
                normal_summary=(
                    "A new wave of optical interconnects promises noticeably lower latency "
                    "for large-scale inference clusters. Benchmarks released overnight show "
                    "a 35% drop in rack-level power draw under sustained load."
                ),
                category="Hardware",
                source_name="Ars Technica",
                source_url="https://arstechnica.com/example-chips",
                image_prompt="Sleek glowing silicon wafer and optical fibers in dark studio lighting.",
            ),
            TechStory(
                doom_headline="Browser Guilds Deliver Passkey Sync to Forgetful Citizens",
                doom_summary=(
                    "Cross-platform passkey portability now ships with end-to-end encrypted sync, "
                    "sparing mortals from reusing 'Password123' across Battleworld. Doom approves "
                    "of any measure that reduces embarrassing breaches."
                ),
                normal_headline="Major Browser Ships Built-In Passkey Sync Across Devices",
                normal_summary=(
                    "Cross-platform passkey portability just got a welcome upgrade with "
                    "end-to-end encrypted credential sync. Security researchers praised the "
                    "move for removing one more excuse to reuse 'Password123'."
                ),
                category="Cybersecurity",
                source_name="The Verge",
                source_url="https://www.theverge.com/example-passkeys",
                image_prompt="Minimalist glowing geometric lock made of light beams.",
            ),
            TechStory(
                doom_headline="Open Compiler Forges Cut WebAssembly Build Delays in Half",
                doom_summary=(
                    "A parallel linking backend trims cold WebAssembly compile times nearly in half "
                    "for Rust and C++ artifacts. Even without Doom's oversight, CI pipelines now "
                    "finish before the morning tea cools."
                ),
                normal_headline="Open Compiler Toolchain Accelerates WebAssembly Builds",
                normal_summary=(
                    "Maintainers unveiled a parallel linking backend that trims cold "
                    "WebAssembly compile times nearly in half for large Rust and C++ apps. "
                    "Early adopters report smoother CI pipelines without changing build scripts."
                ),
                category="Software",
                source_name="TechCrunch",
                source_url="https://techcrunch.com/example-wasm",
                image_prompt="Abstract interlocking metallic gears transforming into clean light streams.",
            ),
        ],
    )


def _make_png_bytes(width: int = 1376, height: int = 768) -> bytes:
    img = Image.new("RGB", (width, height), color=(30, 80, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_parse_digest_json_strips_fences():
    digest = _sample_digest()
    fenced = f"```json\n{digest.model_dump_json()}\n```"
    parsed = _parse_digest_json(fenced)
    assert len(parsed.stories) == 3
    assert parsed.stories[0].category == "Hardware"


def test_parse_rss_and_atom_feeds_with_media():
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0" xmlns:media="http://search.yahoo.com/mrss/">
      <channel><title>TechCrunch</title>
        <item>
          <title>AI Chip Startup Raises &amp; Ships</title>
          <link>https://techcrunch.com/post-1</link>
          <pubDate>Sat, 12 Dec 2026 10:00:00 GMT</pubDate>
          <description>&lt;p&gt;New silicon delivers 2x perf.&lt;/p&gt;</description>
          <media:content url="https://techcrunch.com/hero.jpg" medium="image"/>
        </item>
      </channel>
    </rss>"""
    rss_items = parse_feed_xml(rss_xml, "https://techcrunch.com/feed/")
    assert len(rss_items) == 1
    assert rss_items[0].title == "AI Chip Startup Raises & Ships"
    assert rss_items[0].snippet == "New silicon delivers 2x perf."
    assert rss_items[0].image_url == "https://techcrunch.com/hero.jpg"

    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>The Verge</title>
      <entry>
        <title>Browser Passkey Update</title>
        <link rel="alternate" href="https://www.theverge.com/post-2"/>
        <updated>2026-12-12T12:00:00Z</updated>
        <summary type="html">&lt;img src="https://www.theverge.com/img.png"/&gt; &lt;b&gt;Encrypted&lt;/b&gt; sync.</summary>
      </entry>
    </feed>"""
    atom_items = parse_feed_xml(atom_xml, "https://www.theverge.com/rss/index.xml")
    assert len(atom_items) == 1
    assert atom_items[0].url == "https://www.theverge.com/post-2"
    assert atom_items[0].image_url == "https://www.theverge.com/img.png"


def test_fetch_tech_news_rss_mode_attaches_rss_images():
    digest = _sample_digest()
    sample_articles = [
        FeedArticle(
            "Story 1",
            "https://arstechnica.com/example-chips",
            "Ars Technica",
            "",
            "Snippet 1",
            image_url="https://arstechnica.com/chip-hero.jpg",
        ),
        FeedArticle("Story 2", "https://www.theverge.com/example-passkeys", "The Verge", "", "Snippet 2"),
        FeedArticle("Story 3", "https://techcrunch.com/example-wasm", "TechCrunch", "", "Snippet 3"),
    ]
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text=digest.model_dump_json()
    )

    with patch("src.news_fetcher.fetch_rss_articles", return_value=sample_articles):
        result = fetch_tech_news(
            now=datetime(2026, 12, 12, 7, 0, tzinfo=ZoneInfo("America/New_York")),
            client=mock_client,
            mode="rss",
        )
    assert len(result.stories) == 3
    assert result.stories[0].article_image_url == "https://arstechnica.com/chip-hero.jpg"


def test_extract_grounding_citations_and_url_fallback():
    digest = _sample_digest()
    digest.stories[0].source_url = "not-a-valid-url"

    citation = SimpleNamespace(
        type="url_citation",
        url="https://arstechnica.com/grounded-article",
        title="Ars Technica",
    )
    block = SimpleNamespace(type="text", annotations=[citation])
    step = SimpleNamespace(type="model_output", content=[block])
    mock_interaction = SimpleNamespace(
        steps=[step],
        output_text=digest.model_dump_json(),
    )

    citations = _extract_grounding_citations(mock_interaction)
    assert citations == [{"url": "https://arstechnica.com/grounded-article", "title": "Ars Technica"}]

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = mock_interaction

    result = fetch_tech_news(
        now=datetime(2026, 12, 12, 7, 0, tzinfo=ZoneInfo("America/New_York")),
        client=mock_client,
        mode="google_search",
    )
    assert result.stories[0].source_url == "https://arstechnica.com/grounded-article"


def test_extract_meta_image_urls():
    html_doc = """
    <html><head>
      <meta content="/assets/hero.jpg?w=1200&amp;q=80" property="og:image" />
      <meta name="twitter:image" content="https://cdn.example.com/tw.png" />
    </head></html>
    """
    urls = extract_meta_image_urls(html_doc, "https://example.com/news/post")
    assert urls == [
        "https://example.com/assets/hero.jpg?w=1200&q=80",
        "https://cdn.example.com/tw.png",
    ]


def test_article_image_primary_and_gemini_svg_fallback():
    hero_png = _make_png_bytes(800, 450)
    svg_doc = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">'
        '<rect width="640" height="360" fill="#0f172a"/>'
        '<circle cx="320" cy="180" r="80" fill="#34d399"/>'
        "</svg>"
    )
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(output_text=svg_doc)

    with patch(
        "src.image_generator._fetch_article_hero_image",
        side_effect=[hero_png, None],
    ):
        images = generate_digest_images(
            ["prompt 1", "prompt 2"],
            client=mock_client,
            provider="article_image",
            article_urls=["https://example.com/1", "https://example.com/2"],
            rss_image_urls=["https://example.com/1.jpg", ""],
        )

    assert len(images) == 2
    assert images[0] is not None and images[0].source_kind == "article_image"
    assert images[1] is not None and images[1].source_kind == "gemini_svg"
    assert mock_client.interactions.create.call_count == 1


def test_optimize_image_for_email_resizes_to_jpeg():
    raw_png = _make_png_bytes(1376, 768)
    optimized = optimize_image_for_email(raw_png)

    with Image.open(io.BytesIO(optimized)) as out_img:
        assert out_img.format == "JPEG"
        assert out_img.width == EMAIL_IMAGE_WIDTH
        assert out_img.height == 357


def test_extract_image_bytes_from_output_image_and_steps():
    raw_png = _make_png_bytes(320, 180)
    b64 = base64.b64encode(raw_png).decode("utf-8")

    interaction_direct = SimpleNamespace(
        output_image=SimpleNamespace(data=b64),
        steps=[],
    )
    assert _extract_image_bytes(interaction_direct) == raw_png

    step = SimpleNamespace(
        type="model_output",
        content=[SimpleNamespace(type="image", data=b64)],
    )
    interaction_steps = SimpleNamespace(output_image=None, steps=[step])
    assert _extract_image_bytes(interaction_steps) == raw_png


def test_generate_digest_images_fails_fast_on_free_tier_zero_quota():
    mock_client = MagicMock()
    mock_client.interactions.create.side_effect = RuntimeError(
        "Rate limit exceeded for model gemini-nano-banana-2.1 (limit: 0 input tokens per minute on Free Tier)."
    )

    images = generate_digest_images(
        ["prompt 1", "prompt 2", "prompt 3"],
        client=mock_client,
        model="gemini-nano-banana-2.1",
        provider="gemini",
    )
    assert images == [None, None, None]
    assert mock_client.interactions.create.call_count == 1


def test_gemini_svg_extraction_and_rasterization():
    raw_output = """```svg
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">
      <rect width="640" height="360" fill="#0f172a"/>
      <circle cx="320" cy="180" r="80" fill="#38bdf8"/>
      <text x="10" y="20">Should be stripped</text>
    </svg>
    ```"""
    svg = extract_svg_markup(raw_output)
    assert "<text" not in svg.lower()
    png_bytes = render_svg_to_png(svg)
    jpg_bytes = optimize_image_for_email(png_bytes)
    with Image.open(io.BytesIO(jpg_bytes)) as img:
        assert img.format == "JPEG"
        assert img.size == (640, 360)


def test_build_digest_html_doom_only_with_web_link():
    digest = _sample_digest()
    img_bytes = optimize_image_for_email(_make_png_bytes())
    images = [
        GeneratedImage(cid="story_1", filename="story_1.jpg", mime_type="image/jpeg", data=img_bytes),
        None,
        GeneratedImage(cid="story_3", filename="story_3.jpg", mime_type="image/jpeg", data=img_bytes),
    ]
    dt = datetime(2026, 12, 12, 7, 0, tzinfo=ZoneInfo("America/New_York"))

    cid_html = build_digest_html(
        digest,
        images,
        date=dt,
        use_cid=True,
        image_provider="article_image",
        web_view_url="https://tejasmankeshwar.github.io/NewsLetterz/?mode=normal",
    )
    assert 'src="cid:story_1"' in cid_html
    assert 'src="cid:story_2"' not in cid_html
    assert 'src="cid:story_3"' in cid_html
    assert 'href="https://tejasmankeshwar.github.io/NewsLetterz/?mode=normal"' in cid_html
    assert "Normal Mode ↗" in cid_html
    assert "#1C403B" in cid_html
    assert "#6BBD99" in cid_html
    assert "#F5EEDD" in cid_html
    assert "#255B3F" in cid_html
    assert "linear-gradient" not in cid_html
    assert digest.stories[0].doom_headline in cid_html
    assert digest.stories[0].normal_headline not in cid_html
    assert "Dispatches from the Citadel" not in cid_html

    preview_html = build_digest_html(
        digest,
        images,
        date=dt,
        use_cid=False,
        image_provider="article_image",
        web_view_url="web/index.html?mode=normal",
    )
    assert 'src="story_1.jpg"' in preview_html
    assert 'src="story_3.jpg"' in preview_html
    assert 'href="web/index.html?mode=normal"' in preview_html


def test_build_web_html_interactive_toggle():
    digest = _sample_digest()
    img_bytes = optimize_image_for_email(_make_png_bytes())
    images = [
        GeneratedImage(cid="story_1", filename="story_1.jpg", mime_type="image/jpeg", data=img_bytes),
        None,
        GeneratedImage(cid="story_3", filename="story_3.jpg", mime_type="image/jpeg", data=img_bytes),
    ]
    dt = datetime(2026, 12, 12, 7, 0, tzinfo=ZoneInfo("America/New_York"))

    web_html = build_web_html(digest, images, date=dt, image_provider="article_image")
    assert 'src="story_1.jpg"' in web_html
    assert 'src="story_3.jpg"' in web_html
    assert "#1C403B" in web_html
    assert "#6BBD99" in web_html
    assert "#F5EEDD" in web_html
    assert "#255B3F" in web_html
    assert "linear-gradient" not in web_html
    assert digest.stories[0].normal_headline in web_html
    assert digest.stories[0].doom_headline in web_html
    assert 'id="btn-normal"' in web_html
    assert 'id="btn-doom"' in web_html


def test_build_mime_message_attaches_inline_cid_images():
    img_bytes = optimize_image_for_email(_make_png_bytes())
    images = [
        GeneratedImage(cid="story_1", filename="story_1.jpg", mime_type="image/jpeg", data=img_bytes),
        None,
        GeneratedImage(cid="story_3", filename="story_3.jpg", mime_type="image/jpeg", data=img_bytes),
    ]
    msg = build_mime_message(
        to="test@example.com",
        subject="Daily Tech Digest – December 12",
        html_content='<html><body><img src="cid:story_1"/></body></html>',
        images=images,
    )
    parts = msg.get_payload()
    assert len(parts) == 3
    assert parts[0].get_content_type() == "text/html"
    assert parts[1]["Content-ID"] == "<story_1>"
    assert parts[2]["Content-ID"] == "<story_3>"


def test_call_with_model_fallback_switches_on_daily_quota_429():
    calls = []

    def _fake_call(model_name: str):
        calls.append(model_name)
        if model_name == "gemini-4-hydrogen":
            raise RuntimeError(
                "Rate limit exceeded for model gemini-4-hydrogen (limit: 20 requests per day on Free Tier). "
                "Please upgrade your tier at https://ai.dev/rate-limit."
            )
        return "ok"

    result = call_with_model_fallback(
        ["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
        _fake_call,
        label="Test fallback",
    )
    assert result == "ok"
    assert calls == ["gemini-4-hydrogen", "gemini-3.5-flash-lite"]


def test_normalize_hex_color_and_custom_theme():
    assert normalize_hex_color("326789", "#000000") == "#326789"
    assert normalize_hex_color(" #e65c4f ", "#000000") == "#E65C4F"
    assert normalize_hex_color("bad", "#326789") == "#326789"

    light_btn_theme = build_theme_colors("#16587B", "#84B3CE", "#F5EEDD", "#84B3CE")
    assert light_btn_theme["button_text"] == "#16587B"
    dark_btn_theme = build_theme_colors("#16587B", "#84B3CE", "#F5EEDD", "#16587B")
    assert dark_btn_theme["button_text"] == "#F5EEDD"

    digest = _sample_digest()
    custom = {
        "primary": "#112233",
        "secondary": "#445566",
        "text": "#EEEEEE",
        "tertiary": "#FF6600",
    }
    html = build_digest_html(digest, [None, None, None], colors=custom)
    assert "#112233" in html
    assert "#445566" in html
    assert "#EEEEEE" in html
    assert "#FF6600" in html

    pg_html = build_playground_html(digest, [None, None, None], colors=custom)
    assert 'id="hex-primary"' in pg_html
    assert "#112233" in pg_html
    assert "Copy .env Colors" in pg_html


def test_was_digest_sent_today():
    mock_service = MagicMock()
    mock_service.users.return_value.messages.return_value.list.return_value.execute.return_value = {
        "messages": [{"id": "abc123"}]
    }
    assert was_digest_sent_today(mock_service, "December 12") is True

    mock_service.users.return_value.messages.return_value.list.return_value.execute.return_value = {
        "messages": []
    }
    assert was_digest_sent_today(mock_service, "December 12") is False
