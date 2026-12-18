"""Exact (brute-force) vector search in memory.

Every query is compared with every stored vector, so results are exact and need no index
tuning; the cost is O(chunks x dimensions) per query in pure Python. It suits tests, small
corpora and evaluation baselines (exact search is the reference an approximate index is
measured against). Larger corpora belong in the pgvector store.
"""

import math
from collections.abc import Collection, Sequence

from rag_system.embeddings.base import Vector
from rag_system.models import Chunk
from rag_system.storage.base import (
    EmbeddingMismatchError,
    MetadataFilter,
    SearchHit,
    matches,
    ranking_key,
)


class InMemoryVectorStore:
    def __init__(self, *, model_name: str, dimensions: int) -> None:
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if dimensions < 1:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self._model_name = model_name
        self._dimensions = dimensions
        self._entries: dict[str, tuple[Chunk, Vector]] = {}

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def __len__(self) -> int:
        return len(self._entries)

    def chunk_ids(self) -> set[str]:
        return set(self._entries)

    def delete(self, ids: Collection[str]) -> int:
        """Remove the chunks with these ids; returns how many were stored."""
        removed = 0
        for chunk_id in ids:
            if self._entries.pop(chunk_id, None) is not None:
                removed += 1
        return removed

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        """Upsert chunks with their vectors (stored L2-normalized).

        Raises:
            ValueError: ``chunks`` and ``vectors`` differ in length.
            EmbeddingMismatchError: a vector has the wrong number of dimensions.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        normalized = [self._normalize(vector) for vector in vectors]
        for chunk, vector in zip(chunks, normalized, strict=True):
            self._entries[chunk.id] = (chunk, vector)

    def search(self, query: Vector, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        """The ``k`` chunks most similar to ``query`` (cosine), best first.

        A zero query vector (e.g. text with no word token) matches nothing and returns no hits.
        """
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        unit_query = self._normalize(query)
        if not any(unit_query):
            return []
        hits = [
            SearchHit(chunk, math.fsum(a * b for a, b in zip(unit_query, vector, strict=True)))
            for chunk, vector in self._entries.values()
            if matches(chunk, where)
        ]
        hits.sort(key=ranking_key)
        return hits[:k]

    def _normalize(self, vector: Vector) -> Vector:
        if len(vector) != self._dimensions:
            raise EmbeddingMismatchError(
                f"vector has {len(vector)} dimensions, store '{self._model_name}' "
                f"expects {self._dimensions}"
            )
        norm = math.sqrt(math.fsum(value * value for value in vector))
        if norm == 0.0:
            return [0.0] * self._dimensions
        return [value / norm for value in vector]
