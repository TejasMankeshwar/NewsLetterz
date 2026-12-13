"""Shared Gemini API client and retry helpers."""

import random
import time

from google import genai

from src.config import GEMINI_API_KEY, logger

MAX_RETRIES = 3
BASE_RETRY_DELAY = 2.0


def make_gemini_client(timeout_ms: int = 120_000) -> genai.Client:
    """Create a Gemini client with SDK auto-retry disabled so quota 429s fail fast."""
    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options={
            "timeout": timeout_ms,
            "retry_options": {"attempts": 1},
        },
    )


def is_non_retryable_quota_error(exc: Exception) -> bool:
    """Return True for hard tier/billing 429 limits (e.g., Free Tier limit: 0)."""
    msg = str(exc).lower()
    return (
        "limit: 0" in msg
        or "check your plan and billing details" in msg
        or "upgrade your tier" in msg
    )


def retry_interaction(call_fn, label: str):
    """Execute a Gemini call with exponential backoff on transient errors only."""
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return call_fn()
        except Exception as exc:
            last_exc = exc
            if is_non_retryable_quota_error(exc) or attempt == MAX_RETRIES:
                break
            delay = BASE_RETRY_DELAY * (2 ** (attempt - 1)) + random.uniform(0, 1.0)
            logger.warning(
                f"{label} failed (attempt {attempt}/{MAX_RETRIES}): {exc}. "
                f"Retrying in {delay:.1f}s..."
            )
            time.sleep(delay)
    raise RuntimeError(f"{label} failed: {last_exc}") from last_exc


def call_with_model_fallback(
    models: list[str],
    call_for_model,
    label: str,
):
    """Try primary model with retries, falling back to secondary models on failure."""
    unique_models = [m for i, m in enumerate(models) if m and m not in models[:i]]
    last_exc = None
    for idx, model_name in enumerate(unique_models):
        try:
            return retry_interaction(lambda m=model_name: call_for_model(m), f"{label} ({model_name})")
        except Exception as exc:
            last_exc = exc
            if is_non_retryable_quota_error(exc):
                raise
            if idx < len(unique_models) - 1:
                logger.warning(
                    f"Model {model_name} unavailable ({exc}); falling back to {unique_models[idx + 1]}."
                )
    raise RuntimeError(f"{label} failed across models {unique_models}: {last_exc}") from last_exc
