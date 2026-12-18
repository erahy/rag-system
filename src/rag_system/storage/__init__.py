"""Vector storage behind one ``VectorStore`` protocol."""

from rag_system.storage.base import (
    DOCUMENT_ID_KEY,
    ChunkingMismatchError,
    EmbeddingMismatchError,
    MetadataFilter,
    SearchHit,
    StorageError,
    StorageUnavailableError,
    VectorStore,
    matches,
    ranking_key,
)
from rag_system.storage.factory import build_store
from rag_system.storage.memory import InMemoryVectorStore

__all__ = [
    "DOCUMENT_ID_KEY",
    "ChunkingMismatchError",
    "EmbeddingMismatchError",
    "InMemoryVectorStore",
    "MetadataFilter",
    "SearchHit",
    "StorageError",
    "StorageUnavailableError",
    "VectorStore",
    "build_store",
    "matches",
    "ranking_key",
]
