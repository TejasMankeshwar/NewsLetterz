"""
NewsLetterz AI Image Generator
Supports multiple image sourcing backends:
  - 'article_image' : Primary blog hero image (RSS media / og:image / twitter:image)
                      optimized to 640px JPEG, with automatic 'gemini_svg' fallback
  - 'gemini_svg'    : Free-tier Gemini 4 Hydrogen vector SVG artwork rasterized via resvg_py
  - 'pollinations'  : Free external FLUX image API (no key required; 45s/IP cooldown)
  - 'huggingface'   : Hugging Face Inference API (requires free HF_TOKEN)
  - 'gemini'        : Paid-tier Gemini Nano Banana native image generation
"""

import base64
import html
import io
import random
import re
import time
import urllib.parse
from dataclasses import dataclass

import httpx2
import resvg_py
from google import genai
from PIL import Image

from src.config import (
    GEMINI_FALLBACK_TEXT_MODEL,
    GEMINI_IMAGE_MODEL,
    GEMINI_TEXT_MODEL,
    HF_TOKEN,
    IMAGE_PROVIDER,
    POLLINATIONS_API_KEY,
    logger,
)
from src.gemini_utils import (
    call_with_model_fallback,
    is_non_retryable_quota_error,
    make_gemini_client,
)

MAX_RETRIES = 3
BASE_RETRY_DELAY = 2.0
EMAIL_IMAGE_WIDTH = 640
EMAIL_IMAGE_HEIGHT = 360
MIN_ARTICLE_IMAGE_WIDTH = 200
MIN_ARTICLE_IMAGE_HEIGHT = 100

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,image/avif,image/webp,image/*,*/*;q=0.8",
}

STYLE_SUFFIX = (
    " Style: modern minimalist tech editorial illustration, clean composition, "
    "rich cohesive lighting, crisp geometric details. Strictly NO text, NO words, "
    "NO letters, NO numbers, NO watermarks."
)


@dataclass
class GeneratedImage:
    """Optimized image ready for inline CID attachment or local preview."""

    cid: str
    filename: str
    mime_type: str
    data: bytes
    source_kind: str = "generated"


def _extract_image_bytes(interaction) -> bytes | None:
    """Extract raw decoded image bytes from a Gemini interaction response."""
    output_img = getattr(interaction, "output_image", None)
    if output_img and getattr(output_img, "data", None):
        return base64.b64decode(output_img.data)

    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for block in getattr(step, "content", None) or []:
            if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                return base64.b64decode(block.data)
    return None


def extract_meta_image_urls(html_text: str, page_url: str) -> list[str]:
    """Extract candidate OpenGraph / Twitter hero image URLs from article HTML."""
    candidates: list[str] = []
    seen: set[str] = set()
    meta_tags = re.findall(r"<meta\b[^>]*>", html_text or "", flags=re.IGNORECASE)
    target_keys = {"og:image", "og:image:secure_url", "twitter:image", "twitter:image:src"}

    for tag in meta_tags:
        key_match = re.search(
            r"""(?:property|name)\s*=\s*["']([^"']+)["']""",
            tag,
            flags=re.IGNORECASE,
        )
        content_match = re.search(
            r"""content\s*=\s*["']([^"']+)["']""",
            tag,
            flags=re.IGNORECASE,
        )
        if not key_match or not content_match:
            continue
        key = key_match.group(1).strip().lower()
        if key not in target_keys:
            continue
        raw_url = html.unescape(content_match.group(1).strip())
        abs_url = urllib.parse.urljoin(page_url, raw_url)
        if abs_url.startswith("http") and abs_url not in seen:
            seen.add(abs_url)
            candidates.append(abs_url)
    return candidates


def _validate_and_download_image(http: httpx2.Client, image_url: str) -> bytes | None:
    """Download an image URL and verify it meets minimum editorial dimensions."""
    try:
        resp = http.get(image_url, headers=BROWSER_HEADERS)
        resp.raise_for_status()
        with Image.open(io.BytesIO(resp.content)) as img:
            w, h = img.size
            if w < MIN_ARTICLE_IMAGE_WIDTH or h < MIN_ARTICLE_IMAGE_HEIGHT:
                logger.info(
                    f"Skipping undersized image {image_url} ({w}x{h})"
                )
                return None
        return resp.content
    except Exception as exc:
        logger.debug(f"Could not download candidate image {image_url}: {exc}")
        return None


def _fetch_article_hero_image(article_url: str, rss_image_url: str = "") -> bytes | None:
    """Attempt to retrieve the lead hero image attached to a blog article."""
    candidates: list[str] = []
    if rss_image_url and rss_image_url.startswith("http"):
        candidates.append(rss_image_url)

    with httpx2.Client(timeout=12.0, follow_redirects=True) as http:
        if article_url and article_url.startswith("http"):
            try:
                page_resp = http.get(article_url, headers=BROWSER_HEADERS)
                page_resp.raise_for_status()
                for meta_url in extract_meta_image_urls(page_resp.text, str(page_resp.url)):
                    if meta_url not in candidates:
                        candidates.append(meta_url)
            except Exception as exc:
                logger.info(f"Could not fetch article page {article_url} for og:image: {exc}")

        for img_url in candidates:
            raw = _validate_and_download_image(http, img_url)
            if raw is not None:
                logger.info(f"Fetched blog hero image from {img_url}")
                return raw

    return None


def extract_svg_markup(raw_text: str) -> str:
    """Extract a standalone <svg>...</svg> document from model output."""
    cleaned = (raw_text or "").strip()
    match = re.search(r"(<svg\b[^>]*>.*?</svg>)", cleaned, re.DOTALL | re.IGNORECASE)
    if not match:
        raise ValueError("Model output did not contain a valid <svg>...</svg> block")
    svg = match.group(1)
    svg = re.sub(r"<text\b[^>]*>.*?</text>", "", svg, flags=re.DOTALL | re.IGNORECASE)
    return svg


def render_svg_to_png(svg_markup: str) -> bytes:
    """Rasterize an SVG string to PNG bytes at 640x360."""
    return resvg_py.svg_to_bytes(
        svg_string=svg_markup,
        width=EMAIL_IMAGE_WIDTH,
        height=EMAIL_IMAGE_HEIGHT,
    )


def optimize_image_for_email(
    raw_bytes: bytes,
    target_width: int = EMAIL_IMAGE_WIDTH,
    target_height: int = EMAIL_IMAGE_HEIGHT,
) -> bytes:
    """Resize and JPEG-compress a generated image so inline email attachments stay fast."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb_img = img.convert("RGB")
        rgb_img.thumbnail((target_width, target_height * 2), Image.Resampling.LANCZOS)
        if rgb_img.width > target_width:
            new_height = round(rgb_img.height * (target_width / rgb_img.width))
            rgb_img = rgb_img.resize((target_width, new_height), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb_img.save(buf, format="JPEG", quality=88, optimize=True)
        return buf.getvalue()


def _generate_via_gemini_svg(
    prompt: str,
    api_client: genai.Client,
    model: str | None = None,
) -> bytes:
    """Ask Gemini 4 Hydrogen to design a rich editorial vector SVG and rasterize it."""
    text_model = model or GEMINI_TEXT_MODEL
    svg_prompt = f"""\
Create a visually striking, modern tech editorial vector illustration as a standalone SVG \
for this concept:
{prompt.strip()}

Strict SVG Requirements:
1. Output ONLY raw `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">...</svg>`.
2. Use a rich dark background gradient (`#0b1120` to `#1e293b` or `#0f172a` to `#172554`) \
and layered composition: background grid/glows, strong central focal illustration using \
clean geometric shapes (`<path>`, `<rect>`, `<circle>`, `<polygon>`, `<line>`), `<linearGradient>`, \
`<radialGradient>`, `<filter>` glow/blur, and vibrant accent colors (`#38bdf8`, `#818cf8`, `#34d399`, `#f59e0b`).
3. Strictly NO `<text>` or `<tspan>` elements, NO letters, NO words, NO `<image>` tags, NO `<script>`.
4. Make the artwork detailed, balanced, and unmistakably tailored to the story concept.
"""
    interaction = call_with_model_fallback(
        [text_model, GEMINI_FALLBACK_TEXT_MODEL],
        lambda m: api_client.interactions.create(
            model=m,
            input=svg_prompt,
        ),
        label="Gemini SVG illustration",
    )
    svg_markup = extract_svg_markup(interaction.output_text or "")
    return render_svg_to_png(svg_markup)


def _generate_via_gemini_native(
    prompt: str,
    api_client: genai.Client,
    model: str | None = None,
) -> bytes:
    """Generate a raster image using Gemini Nano Banana (requires Paid Tier)."""
    image_model = model or GEMINI_IMAGE_MODEL
    interaction = api_client.interactions.create(
        model=image_model,
        input=f"{prompt.strip()}{STYLE_SUFFIX}",
        response_format={
            "type": "image",
            "aspect_ratio": "16:9",
            "image_size": "1K",
        },
    )
    raw_bytes = _extract_image_bytes(interaction)
    if not raw_bytes:
        raise ValueError("Model completed without returning image bytes")
    return raw_bytes


def _generate_via_pollinations(prompt: str, story_index: int) -> bytes:
    """Generate a FLUX image via Pollinations.ai (no key required; honors 45s/IP limit)."""
    encoded = urllib.parse.quote(f"{prompt.strip()}{STYLE_SUFFIX}")
    seed = int(time.time()) + story_index * 101
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={EMAIL_IMAGE_WIDTH}&height={EMAIL_IMAGE_HEIGHT}"
        f"&model=flux&nologo=true&seed={seed}"
    )
    headers = {"User-Agent": "NewsLetterz/1.0"}
    if POLLINATIONS_API_KEY:
        headers["Authorization"] = f"Bearer {POLLINATIONS_API_KEY}"

    with httpx2.Client(timeout=90.0, follow_redirects=True) as http:
        for attempt in range(1, 5):
            resp = http.get(url, headers=headers)
            content_type = resp.headers.get("content-type", "")
            if resp.status_code == 200 and content_type.startswith("image/"):
                return resp.content

            if resp.status_code == 402:
                match = re.search(r"Retry after (\d+)s", resp.text)
                wait_s = (int(match.group(1)) + 2) if match else 46
                logger.info(
                    f"Pollinations free IP cooldown active; waiting {wait_s}s before image {story_index}..."
                )
                time.sleep(wait_s)
                continue

            if resp.status_code in {429, 500, 502, 503, 504} and attempt < 4:
                wait_s = 6 * attempt
                logger.warning(
                    f"Pollinations returned {resp.status_code}; retrying in {wait_s}s..."
                )
                time.sleep(wait_s)
                continue

            raise RuntimeError(
                f"Pollinations failed ({resp.status_code}): {resp.text[:250]}"
            )

    raise RuntimeError("Pollinations failed after retries")


def _generate_via_huggingface(prompt: str) -> bytes:
    """Generate an image via Hugging Face free serverless inference (requires HF_TOKEN)."""
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN is not set in .env for 'huggingface' image provider")
    url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"inputs": f"{prompt.strip()}{STYLE_SUFFIX}"}
    with httpx2.Client(timeout=90.0) as http:
        resp = http.post(url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Hugging Face error ({resp.status_code}): {resp.text[:250]}")
        return resp.content


def generate_story_image(
    prompt: str,
    story_index: int,
    client: genai.Client | None = None,
    model: str | None = None,
    provider: str | None = None,
    article_url: str = "",
    rss_image_url: str = "",
) -> tuple[GeneratedImage | None, bool]:
    """
    Retrieve or generate an optimized 640px JPEG image for a tech news story.

    When provider='article_image', fetches the blog's own hero image first and
    automatically falls back to 'gemini_svg' if no usable article image is available.
    Returns (GeneratedImage | None, quota_blocked).
    """
    active_provider = (provider or IMAGE_PROVIDER).lower()
    api_client = client or make_gemini_client(timeout_ms=300_000)

    if active_provider == "article_image":
        logger.info(f"Fetching lead blog image for story {story_index}/3...")
        hero_bytes = _fetch_article_hero_image(article_url, rss_image_url=rss_image_url)
        if hero_bytes is not None:
            optimized = optimize_image_for_email(hero_bytes)
            logger.info(
                f"Using article hero image for story {story_index} ({len(optimized) / 1024:.1f} KB JPEG)"
            )
            return (
                GeneratedImage(
                    cid=f"story_{story_index}",
                    filename=f"story_{story_index}.jpg",
                    mime_type="image/jpeg",
                    data=optimized,
                    source_kind="article_image",
                ),
                False,
            )
        logger.info(
            f"No usable article image for story {story_index}; falling back to 'gemini_svg'."
        )
        active_provider = "gemini_svg"

    def _run_once() -> bytes:
        if active_provider == "gemini_svg":
            return _generate_via_gemini_svg(prompt, api_client=api_client, model=model)
        if active_provider == "pollinations":
            return _generate_via_pollinations(prompt, story_index=story_index)
        if active_provider == "huggingface":
            return _generate_via_huggingface(prompt)
        if active_provider == "gemini":
            return _generate_via_gemini_native(prompt, api_client=api_client, model=model)
        raise ValueError(f"Unknown image provider: {active_provider}")

    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            logger.info(
                f"Generating image {story_index}/3 via '{active_provider}' "
                f"(attempt {attempt}/{MAX_RETRIES})..."
            )
            raw_bytes = _run_once()
            optimized = optimize_image_for_email(raw_bytes)
            logger.info(
                f"Generated image {story_index} ({len(optimized) / 1024:.1f} KB optimized JPEG)"
            )
            return (
                GeneratedImage(
                    cid=f"story_{story_index}",
                    filename=f"story_{story_index}.jpg",
                    mime_type="image/jpeg",
                    data=optimized,
                    source_kind=active_provider,
                ),
                False,
            )
        except Exception as exc:
            last_exc = exc
            if is_non_retryable_quota_error(exc):
                logger.warning(
                    f"Image provider '{active_provider}' has 0 quota on your API tier: {exc}"
                )
                return None, True
            if attempt < MAX_RETRIES:
                delay = BASE_RETRY_DELAY * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
                logger.warning(
                    f"Image {story_index} generation failed: {exc}. Retrying in {delay:.1f}s..."
                )
                time.sleep(delay)

    logger.error(f"Giving up on image {story_index} after {MAX_RETRIES} attempts: {last_exc}")
    return None, False


def generate_digest_images(
    prompts: list[str],
    client: genai.Client | None = None,
    model: str | None = None,
    provider: str | None = None,
    article_urls: list[str] | None = None,
    rss_image_urls: list[str] | None = None,
) -> list[GeneratedImage | None]:
    """Retrieve or generate one illustration for each story."""
    active_provider = (provider or IMAGE_PROVIDER).lower()
    api_client = client or make_gemini_client(timeout_ms=300_000)
    results: list[GeneratedImage | None] = []
    for idx, prompt in enumerate(prompts, start=1):
        art_url = article_urls[idx - 1] if article_urls and idx - 1 < len(article_urls) else ""
        rss_img = rss_image_urls[idx - 1] if rss_image_urls and idx - 1 < len(rss_image_urls) else ""
        img, quota_blocked = generate_story_image(
            prompt,
            idx,
            client=api_client,
            model=model,
            provider=active_provider,
            article_url=art_url,
            rss_image_url=rss_img,
        )
        results.append(img)
        if quota_blocked:
            logger.warning(
                "Skipping remaining image generations due to 0 API tier quota."
            )
            results.extend([None] * (len(prompts) - len(results)))
            break
    return results
