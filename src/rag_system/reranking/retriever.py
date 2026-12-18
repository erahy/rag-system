"""Retrieve-then-rerank as a :class:`Retriever`, so evaluation and generation need no changes."""

from rag_system.reranking.base import RerankedHit, Reranker
from rag_system.retrieval.base import Retriever
from rag_system.storage.base import MetadataFilter, SearchHit


class RerankingRetriever:
    """Takes ``max(k, candidate_depth)`` hits from ``retriever``, reranks them and returns ``k``.

    The reranker only reorders the candidates, so a chunk the first stage ranked below the
    candidate depth cannot be returned. Returned scores are the reranker's; ties keep the
    first-stage order (which is itself deterministic) rather than chunk-id order.
    """

    def __init__(
        self, retriever: Retriever, reranker: Reranker, *, candidate_depth: int = 20
    ) -> None:
        if candidate_depth < 1:
            raise ValueError(f"candidate_depth must be positive, got {candidate_depth}")
        self._retriever = retriever
        self._reranker = reranker
        self._candidate_depth = candidate_depth

    @property
    def name(self) -> str:
        return f"rerank:{self._reranker.name},depth={self._candidate_depth}[{self._retriever.name}]"

    def close(self) -> None:
        """Close the reranker's connections, if it holds any."""
        close = getattr(self._reranker, "close", None)
        if callable(close):
            close()

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        """The ``k`` best candidates after reranking, best first, with the reranker's scores.

        Raises:
            ValueError: ``query`` is empty or whitespace, or ``k`` is not positive.
        """
        return [SearchHit(hit.chunk, hit.score) for hit in self.retrieve_reranked(query, k, where)]

    def retrieve_reranked(
        self, query: str, k: int, where: MetadataFilter | None = None
    ) -> list[RerankedHit]:
        """Like :meth:`retrieve`, keeping each hit's first-stage rank and score."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        candidates = self._retriever.retrieve(query, max(k, self._candidate_depth), where)
        return self._reranker.rerank(query, candidates, k)
