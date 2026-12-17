"""Vector storage behind one ``VectorStore`` protocol."""

from rag_system.storage.base import (
    DOCUMENT_ID_KEY,
    EmbeddingMismatchError,
    MetadataFilter,
    SearchHit,
    StorageError,
    VectorStore,
    matches,
    ranking_key,
)
from rag_system.storage.memory import InMemoryVectorStore

__all__ = [
    "DOCUMENT_ID_KEY",
    "EmbeddingMismatchError",
    "InMemoryVectorStore",
    "MetadataFilter",
    "SearchHit",
    "StorageError",
    "VectorStore",
    "matches",
    "ranking_key",
]
