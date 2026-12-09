"""The vector-store contract shared by every storage backend."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple, Protocol

from rag_system.embeddings.base import Vector
from rag_system.models import Chunk, MetadataValue

type MetadataFilter = Mapping[str, MetadataValue]
"""Exact-match conditions on chunk metadata; every key must be present and equal.

The reserved key ``document_id`` matches the chunk's document instead of its metadata.
"""

DOCUMENT_ID_KEY = "document_id"


class StorageError(Exception):
    """Base class for storage failures."""


class EmbeddingMismatchError(StorageError):
    """Vectors from a different embedding model, or of a different size, than the store holds.

    Mixing models in one index makes scores meaningless, so stores refuse it.
    """


class SearchHit(NamedTuple):
    chunk: Chunk
    score: float
    """Higher is more relevant. Vector stores return cosine similarity in [-1, 1]; retrievers
    may return another scale (BM25 score, fused rank score)."""


class VectorStore(Protocol):
    """Stores chunks with their embeddings and returns the nearest chunks to a query vector.

    A store is bound to one embedding model and dimension. ``add`` upserts by chunk id, so
    re-indexing the same chunks is idempotent. ``search`` returns at most ``k`` hits, best first,
    ties broken by chunk id so results are deterministic.
    """

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None: ...

    def search(
        self, query: Vector, k: int, where: MetadataFilter | None = None
    ) -> list[SearchHit]: ...

    def __len__(self) -> int: ...


def matches(chunk: Chunk, where: MetadataFilter | None) -> bool:
    """Whether ``chunk`` satisfies every condition in ``where``."""
    if not where:
        return True
    for key, expected in where.items():
        if key == DOCUMENT_ID_KEY:
            if chunk.document_id != expected:
                return False
        elif key not in chunk.metadata or chunk.metadata[key] != expected:
            return False
    return True
