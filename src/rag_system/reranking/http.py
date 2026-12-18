"""Client for ``POST {base_url}/rerank`` endpoints that take a query and a list of documents.

Jina, Cohere, vLLM and llama.cpp's server document this request and response shape::

    {"model": ..., "query": ..., "documents": ["...", ...], "top_n": N}
    {"results": [{"index": 0, "relevance_score": 0.93}, ...]}

One ``rerank`` call is one request with the text of every candidate. ``top_n`` is the number of
candidates, so the server scores all of them and the cut to ``top_k`` and the tie order stay here.
Every candidate must come back exactly once with a finite score; anything else is a
:class:`RerankResponseError` rather than a silently shorter ranking. Scores may be probabilities or
raw logits, depending on the server, and only their order is used.

The API key is optional, sent only in the ``Authorization`` header, and never logged, put into an
error message or shown by ``repr``.
"""

import logging
import time
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Annotated, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from rag_system._http import RetryingPost
from rag_system.reranking.base import RerankedHit
from rag_system.reranking.errors import RerankProviderError, RerankResponseError
from rag_system.storage.base import SearchHit

logger = logging.getLogger(__name__)


class _Result(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: Annotated[int, Field(strict=True, ge=0)]
    relevance_score: Annotated[float, Field(strict=True, allow_inf_nan=False)]


class _RerankResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    results: list[_Result]


class HttpReranker:
    """Retrying rerank client. Use as a context manager or call ``close()``."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://localhost:8080/v1",
        api_key: SecretStr | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
        backoff: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model:
            raise ValueError("model must not be empty")
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self._model = model
        self._has_key = api_key is not None
        headers = {"Accept": "application/json"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._url = f"{base_url.rstrip('/')}/rerank"
        self._client = httpx.Client(headers=headers, timeout=timeout, transport=transport)
        self._post = RetryingPost(
            client=self._client,
            url=self._url,
            max_retries=max_retries,
            backoff=backoff,
            sleep=sleep,
            error=RerankProviderError,
            logger=logger,
            label=f"rerank request to model {model}",
            api_key=api_key,
        )

    @property
    def name(self) -> str:
        return f"http:{self._model}"

    def __repr__(self) -> str:
        key = "set" if self._has_key else "none"
        return f"HttpReranker(model={self._model!r}, url={self._url!r}, api_key={key})"

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[RerankedHit]:
        """The ``top_k`` candidates the model scores highest, best first; no request without hits.

        Raises:
            ValueError: ``query`` is empty or whitespace, or ``top_k`` is not positive.
            RerankProviderError: the server is unreachable or answered with an error status.
            RerankResponseError: the answer does not score every candidate exactly once.
        """
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not hits:
            return []
        response = self._post(
            {
                "model": self._model,
                "query": query,
                "documents": [hit.chunk.text for hit in hits],
                "top_n": len(hits),
            }
        )
        scores = self._scores(response, expected=len(hits))
        reranked = [
            RerankedHit(hit.chunk, score, rank, hit.score)
            for rank, (hit, score) in enumerate(zip(hits, scores, strict=True), start=1)
        ]
        reranked.sort(key=lambda item: (-item.score, item.retrieval_rank))
        return reranked[:top_k]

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

    def _scores(self, response: httpx.Response, *, expected: int) -> list[float]:
        """The score of each candidate, in the order the candidates were sent."""
        try:
            results = _RerankResponse.model_validate_json(response.content).results
        except ValidationError as exc:
            first = exc.errors()[0]
            raise RerankResponseError(
                f"invalid rerank response: {exc.error_count()} validation error(s); "
                f"first: {first['msg']} at {first['loc']}"
            ) from exc
        scores = {result.index: result.relevance_score for result in results}
        if len(results) != expected or scores.keys() != set(range(expected)):
            raise RerankResponseError(
                f"the rerank response has {len(results)} result(s) and must score each of the "
                f"{expected} candidates exactly once"
            )
        return [scores[index] for index in range(expected)]
