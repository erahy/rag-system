"""Build the vector store that ``RAG_STORAGE__*`` selects (ADR 0013)."""

import json

from rag_system.config import ChunkingSettings, StorageBackend, StorageSettings
from rag_system.embeddings.base import Embedder
from rag_system.storage.base import StorageError, VectorStore
from rag_system.storage.memory import InMemoryVectorStore


def chunking_signature(chunking: ChunkingSettings) -> str:
    """The chunking settings as canonical JSON, the form a persistent collection records."""
    return json.dumps(chunking.model_dump(mode="json"), sort_keys=True)


def build_store(
    settings: StorageSettings,
    embedder: Embedder,
    *,
    chunking: ChunkingSettings | None = None,
) -> VectorStore:
    """An empty in-memory store, or the configured pgvector collection, bound to ``embedder``.

    ``chunking``, when given, is recorded by a new pgvector collection and checked against an
    existing one. The caller closes a pgvector store (it holds a pool of database connections).

    Raises:
        StorageError: the pgvector backend is selected but psycopg is not installed.
        StorageUnavailableError: the database cannot be reached.
        EmbeddingMismatchError: the collection holds another embedding model or dimension.
        ChunkingMismatchError: the collection was built with other chunking settings.
    """
    if settings.backend is StorageBackend.MEMORY:
        return InMemoryVectorStore(model_name=embedder.model_name, dimensions=embedder.dimensions)
    assert settings.database_url is not None  # enforced by StorageSettings
    try:
        # Imported here: psycopg is an optional extra and the memory backend must work without it.
        from rag_system.storage.pgvector import PgVectorStore
    except ImportError as error:
        raise StorageError(
            "the pgvector backend needs psycopg; install the 'pgvector' extra "
            "(pip install -e '.[pgvector]')"
        ) from error
    return PgVectorStore(
        settings.database_url.get_secret_value(),
        model_name=embedder.model_name,
        dimensions=embedder.dimensions,
        collection=settings.collection,
        chunking=chunking_signature(chunking) if chunking is not None else None,
        pool_size=settings.pool_size,
    )
