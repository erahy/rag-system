"""Client for OpenAI-compatible ``POST {base_url}/embeddings`` endpoints.

The same request shape is served by OpenAI and by local servers such as Ollama, vLLM and
LM Studio. The API key is optional and is only ever sent in the ``Authorization`` header;
it is never logged or put into error messages.
"""

import logging
import time
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Annotated, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from rag_system.embeddings.base import Vector, validate_texts
from rag_system.embeddings.errors import EmbeddingProviderError, EmbeddingResponseError

logger = logging.getLogger(__name__)

_MAX_BACKOFF_SECONDS = 30.0
_ERROR_BODY_LIMIT = 300

type FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class _EmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: Annotated[int, Field(strict=True, ge=0)]
    embedding: list[FiniteFloat]


class _EmbeddingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: list[_EmbeddingItem]


def _is_retryable(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:_ERROR_BODY_LIMIT]
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return str(error["message"])[:_ERROR_BODY_LIMIT]
        if isinstance(error, str):
            return error[:_ERROR_BODY_LIMIT]
    return response.text[:_ERROR_BODY_LIMIT]


def _retry_after(response: httpx.Response) -> float | None:
    header = response.headers.get("Retry-After")
    if header is None:
        return None
    try:
        seconds = float(header)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class OpenAICompatibleEmbedder:
    """Batched, retrying embeddings client. Use as a context manager or call ``close()``."""

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        base_url: str = "https://api.openai.com/v1",
        api_key: SecretStr | None = None,
        batch_size: int = 64,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model:
            raise ValueError("model must not be empty")
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._backoff = backoff
        self._sleep = sleep
        headers = {"Accept": "application/json"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._client = httpx.Client(headers=headers, timeout=timeout, transport=transport)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        validate_texts(texts)
        vectors: list[Vector] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(list(texts[start : start + self._batch_size])))
        return vectors

    def embed_query(self, text: str) -> Vector:
        return self.embed_documents([text])[0]

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _embed_batch(self, batch: list[str]) -> list[Vector]:
        response = self._post_with_retries({"model": self._model, "input": batch})
        return self._parse(response, expected=len(batch))

    def _post_with_retries(self, payload: dict[str, object]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self._client.post(self._url, json=payload)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise EmbeddingProviderError(
                        f"request to {self._url} failed after {attempt + 1} attempt(s): "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                self._wait(attempt, None, f"{type(exc).__name__}")
                attempt += 1
                continue
            if response.is_success:
                return response
            if not _is_retryable(response.status_code) or attempt >= self._max_retries:
                raise EmbeddingProviderError(
                    f"{self._url} returned HTTP {response.status_code} after {attempt + 1} "
                    f"attempt(s): {_error_detail(response)}",
                    status_code=response.status_code,
                )
            self._wait(attempt, _retry_after(response), f"HTTP {response.status_code}")
            attempt += 1

    def _wait(self, attempt: int, retry_after: float | None, reason: str) -> None:
        delay = retry_after if retry_after is not None else self._backoff * 2**attempt
        delay = min(delay, _MAX_BACKOFF_SECONDS)
        logger.warning(
            "embedding request failed (%s); retry %d/%d in %.2fs",
            reason,
            attempt + 1,
            self._max_retries,
            delay,
        )
        self._sleep(delay)

    def _parse(self, response: httpx.Response, *, expected: int) -> list[Vector]:
        try:
            parsed = _EmbeddingResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise EmbeddingResponseError(
                f"invalid embeddings response: {exc.error_count()} validation error(s); "
                f"first: {exc.errors()[0]['msg']} at {exc.errors()[0]['loc']}"
            ) from exc
        if len(parsed.data) != expected:
            raise EmbeddingResponseError(f"expected {expected} embeddings, got {len(parsed.data)}")
        items = sorted(parsed.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(expected)):
            raise EmbeddingResponseError(
                f"response indices {[item.index for item in parsed.data]} do not cover "
                f"0..{expected - 1} exactly once"
            )
        for item in items:
            if len(item.embedding) != self._dimensions:
                raise EmbeddingResponseError(
                    f"embedding {item.index} has {len(item.embedding)} dimensions, "
                    f"expected {self._dimensions}"
                )
        return [item.embedding for item in items]
