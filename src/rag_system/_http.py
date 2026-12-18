"""Helpers shared by the HTTP model clients (embeddings, chat and reranking)."""

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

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


class ProviderErrorFactory(Protocol):
    """A provider error class: a message and the HTTP status, ``None`` without a response."""

    def __call__(self, message: str, *, status_code: int | None = None) -> Exception: ...


@dataclass(frozen=True)
class RetryingPost:
    """POSTs JSON to one URL, retrying 429, 5xx and transport errors with backoff.

    After ``max_retries`` retries, or at once on any other error status, ``error`` is raised. The
    API key is only used to mask it in an echoed error body.
    """

    client: httpx.Client
    url: str
    max_retries: int
    backoff: float
    sleep: Callable[[float], None]
    error: ProviderErrorFactory
    logger: logging.Logger
    label: str
    """What is being requested, for the retry log line (``chat request to model m``)."""
    api_key: SecretStr | None = None

    def __call__(self, payload: Mapping[str, object]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self.client.post(self.url, json=payload)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise self.error(
                        f"request to {self.url} failed after {attempt + 1} attempt(s): "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                self._wait(attempt, None, type(exc).__name__)
                attempt += 1
                continue
            if response.is_success:
                return response
            if not is_retryable(response.status_code) or attempt >= self.max_retries:
                raise self.error(
                    f"{self.url} returned HTTP {response.status_code} after {attempt + 1} "
                    f"attempt(s): {error_detail(response, self.api_key)}",
                    status_code=response.status_code,
                )
            self._wait(attempt, retry_after(response), f"HTTP {response.status_code}")
            attempt += 1

    def _wait(self, attempt: int, server_delay: float | None, reason: str) -> None:
        delay = backoff_delay(attempt, self.backoff, server_delay)
        self.logger.warning(
            "%s failed (%s); retry %d/%d in %.2fs",
            self.label,
            reason,
            attempt + 1,
            self.max_retries,
            delay,
        )
        self.sleep(delay)
