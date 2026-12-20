"""The vector-store contract shared by every storage backend."""

from collections.abc import Collection, Mapping, Sequence
from typing import NamedTuple, Protocol

from rag_system.embeddings.base import Vector
from rag_system.models import Chunk, MetadataValue

type MetadataFilter = Mapping[str, MetadataValue | frozenset[str]]
"""Exact-match conditions on chunk metadata; every key must be present and equal.

The reserved key ``document_id`` matches the chunk's document instead of its metadata. It also
takes a frozenset of ids, which any of them satisfies (an empty one matches nothing); no other key
does.
"""

DOCUMENT_ID_KEY = "document_id"


class StorageError(Exception):
    """Base class for storage failures."""


class EmbeddingMismatchError(StorageError):
    """Vectors from a different embedding model, or of a different size, than the store holds.

    Mixing models in one index makes scores meaningless, so stores refuse it.
    """


class ChunkingMismatchError(StorageError):
    """A stored collection was built with other chunking settings than the ones in use.

    Chunks cut two ways would both match a query and crowd each other out, so a persistent store
    refuses to be opened, or filled, with another chunking than the one it holds.
    """


class StorageUnavailableError(StorageError):
    """The database could not be reached, refused the connection, or dropped it."""


class SearchHit(NamedTuple):
    chunk: Chunk
    score: float
    """Higher is more relevant. Vector stores return cosine similarity in [-1, 1]; retrievers
    may return another scale (BM25 score, fused rank score)."""


class VectorStore(Protocol):
    """Stores chunks with their embeddings and returns the nearest chunks to a query vector.

    A store is bound to one embedding model and dimension. ``add`` upserts by chunk id, so
    re-indexing the same chunks is idempotent. ``search`` returns at most ``k`` hits, best first,
    ties ordered by :func:`ranking_key` so results are the same on every machine.
    ``chunk_ids`` and ``delete`` let an indexer compare a store with a corpus and bring it up to
    date without embedding chunks it already holds.
    """

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None: ...

    def search(
        self, query: Vector, k: int, where: MetadataFilter | None = None
    ) -> list[SearchHit]: ...

    def chunk_ids(self) -> set[str]: ...

    def delete(self, ids: Collection[str]) -> int: ...

    def __len__(self) -> int: ...


def ranking_key(hit: SearchHit) -> tuple[float, str, int, str]:
    """Sort key for hits: best score first, ties by chunk text, then start offset, then id.

    Ties are not broken by chunk id alone: ids hash the absolute source path, so the order of
    tied chunks (and with it recorded benchmark results) would change with the checkout folder.
    Text and offset are the same everywhere and do not depend on index order. Chunks that still
    tie have identical text, so evidence-based relevance cannot tell them apart.
    """
    return (-hit.score, hit.chunk.text, hit.chunk.start, hit.chunk.id)


def matches(chunk: Chunk, where: MetadataFilter | None) -> bool:
    """Whether ``chunk`` satisfies every condition in ``where``."""
    if not where:
        return True
    for key, expected in where.items():
        if key == DOCUMENT_ID_KEY:
            allowed = expected if isinstance(expected, frozenset) else {expected}
            if chunk.document_id not in allowed:
                return False
        elif key not in chunk.metadata or chunk.metadata[key] != expected:
            return False
    return True
