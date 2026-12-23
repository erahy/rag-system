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

from rag_system._http import RetryingPost
from rag_system.embeddings.base import Vector, validate_texts
from rag_system.embeddings.errors import EmbeddingProviderError, EmbeddingResponseError

logger = logging.getLogger(__name__)

type FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class _EmbeddingItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: Annotated[int, Field(strict=True, ge=0)]
    embedding: list[FiniteFloat]


class _EmbeddingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: list[_EmbeddingItem]


class OpenAICompatibleEmbedder:
    """Batched, retrying embeddings client. Use as a context manager or call ``close()``.

    Some models are trained with a prefix that tells queries from documents (nomic-embed-text,
    e5). ``query_prefix`` and ``document_prefix`` are put in front of the text that is sent; the
    chunks themselves do not change.
    """

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        query_prefix: str = "",
        document_prefix: str = "",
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
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._batch_size = batch_size
        headers = {"Accept": "application/json"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._client = httpx.Client(headers=headers, timeout=timeout, transport=transport)
        self._post = RetryingPost(
            client=self._client,
            url=f"{base_url.rstrip('/')}/embeddings",
            max_retries=max_retries,
            backoff=backoff,
            sleep=sleep,
            error=EmbeddingProviderError,
            logger=logger,
            label="embedding request",
            api_key=api_key,
        )

    @property
    def model_name(self) -> str:
        """The model, and its prefixes when it has any.

        Vectors are only comparable when the prefixes match too, and everything that keeps vectors
        or scores (stores, collections, experiment records) identifies them by this name.
        """
        if not (self._query_prefix or self._document_prefix):
            return self._model
        return f"{self._model}[query={self._query_prefix!r},document={self._document_prefix!r}]"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed(texts, prefix=self._document_prefix)

    def embed_query(self, text: str) -> Vector:
        return self._embed([text], prefix=self._query_prefix)[0]

    def _embed(self, texts: Sequence[str], *, prefix: str) -> list[Vector]:
        validate_texts(texts)
        inputs = [prefix + text for text in texts]
        vectors: list[Vector] = []
        for start in range(0, len(inputs), self._batch_size):
            vectors.extend(self._embed_batch(inputs[start : start + self._batch_size]))
        return vectors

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
        response = self._post({"model": self._model, "input": batch})
        return self._parse(response, expected=len(batch))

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
