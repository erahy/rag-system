"""Small helpers shared by the OpenAI-compatible HTTP clients (embeddings and chat)."""

import httpx
from pydantic import SecretStr

MAX_BACKOFF_SECONDS = 30.0
"""Upper bound on any delay between retries, including a server-requested ``Retry-After``."""

_ERROR_BODY_LIMIT = 300


def is_retryable(status_code: int) -> bool:
    """429 (rate limited) and 5xx are worth retrying; other errors will not change on retry."""
    return status_code == 429 or status_code >= 500


def retry_after(response: httpx.Response) -> float | None:
    """A numeric, non-negative ``Retry-After`` header in seconds; HTTP-date values are ignored."""
    header = response.headers.get("Retry-After")
    if header is None:
        return None
    try:
        seconds = float(header)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def backoff_delay(attempt: int, base: float, server_delay: float | None) -> float:
    """The wait before retry ``attempt + 1``: ``Retry-After`` if given, else exponential, capped."""
    delay = server_delay if server_delay is not None else base * 2**attempt
    return min(delay, MAX_BACKOFF_SECONDS)


def error_detail(response: httpx.Response, secret: SecretStr | None = None) -> str:
    """A short description of an error response, with ``secret`` masked if it is echoed back."""
    detail = response.text[:_ERROR_BODY_LIMIT]
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            detail = str(error["message"])[:_ERROR_BODY_LIMIT]
        elif isinstance(error, str):
            detail = error[:_ERROR_BODY_LIMIT]
    if secret is not None and secret.get_secret_value():
        detail = detail.replace(secret.get_secret_value(), "**********")
    return detail
