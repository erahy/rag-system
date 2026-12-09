"""Hybrid retrieval: reciprocal rank fusion (RRF) of several retrievers' rankings.

Each retriever returns its own top ``max(k, candidate_depth)`` chunks for the query, with the same
metadata filter. A chunk's fused score is the sum, over the retrievers that returned it, of
``1 / (rrf_k + rank)`` with ranks starting at 1; a retriever that did not return the chunk adds
nothing. Only ranks are used, so BM25 scores and cosine similarities never have to be put on one
scale. Fused ties (common: rank 1 + rank 2 equals rank 2 + rank 1) are broken by chunk id.
"""

import math
from collections.abc import Sequence

from rag_system.models import Chunk
from rag_system.retrieval.base import Retriever
from rag_system.storage.base import MetadataFilter, SearchHit


class HybridRetriever:
    def __init__(
        self, retrievers: Sequence[Retriever], *, rrf_k: int = 60, candidate_depth: int = 50
    ) -> None:
        if len(retrievers) < 2:
            raise ValueError(f"fusion needs at least two retrievers, got {len(retrievers)}")
        if rrf_k < 0:
            raise ValueError(f"rrf_k must be >= 0, got {rrf_k}")
        if candidate_depth < 1:
            raise ValueError(f"candidate_depth must be positive, got {candidate_depth}")
        self._retrievers = tuple(retrievers)
        self._rrf_k = rrf_k
        self._candidate_depth = candidate_depth

    @property
    def name(self) -> str:
        parts = ", ".join(retriever.name for retriever in self._retrievers)
        return f"rrf:k={self._rrf_k},depth={self._candidate_depth}[{parts}]"

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        """The ``k`` chunks with the highest fused score, best first.

        Raises:
            ValueError: ``query`` is empty or whitespace, or ``k`` is not positive.
        """
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        depth = max(k, self._candidate_depth)
        chunks: dict[str, Chunk] = {}
        contributions: dict[str, list[float]] = {}
        for retriever in self._retrievers:
            for rank, hit in enumerate(retriever.retrieve(query, depth, where), start=1):
                chunks[hit.chunk.id] = hit.chunk
                contributions.setdefault(hit.chunk.id, []).append(1 / (self._rrf_k + rank))

        hits = [
            SearchHit(chunks[chunk_id], math.fsum(parts))
            for chunk_id, parts in contributions.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.id))
        return hits[:k]
