"""Baseline dense retrieval: embed the query, return the nearest chunks from a vector store."""

from collections.abc import Sequence
from typing import Protocol

from rag_system.embeddings.base import Embedder, embed_chunks
from rag_system.models import Chunk
from rag_system.storage.base import EmbeddingMismatchError, MetadataFilter, SearchHit, VectorStore


class Retriever(Protocol):
    """Anything that ranks chunks for a query: dense, keyword (BM25) or hybrid."""

    @property
    def name(self) -> str: ...

    def retrieve(
        self, query: str, k: int, where: MetadataFilter | None = None
    ) -> list[SearchHit]: ...


class DenseRetriever:
    """Embeds chunks into a :class:`VectorStore` and answers queries by vector similarity.

    The embedder and the store must agree on model and dimensions; a store built for another
    model is refused rather than silently returning meaningless scores.
    """

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        if embedder.model_name != store.model_name or embedder.dimensions != store.dimensions:
            raise EmbeddingMismatchError(
                f"embedder {embedder.model_name} ({embedder.dimensions} dims) does not match "
                f"store {store.model_name} ({store.dimensions} dims)"
            )
        self._embedder = embedder
        self._store = store

    @property
    def name(self) -> str:
        return f"dense:{self._embedder.model_name}"

    def index(self, chunks: Sequence[Chunk]) -> int:
        """Embed and store ``chunks`` (upsert); returns how many were indexed."""
        if not chunks:
            return 0
        embedded = embed_chunks(self._embedder, chunks)
        self._store.add(chunks, [item.vector for item in embedded])
        return len(chunks)

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        if not query.strip():
            raise ValueError("query must not be empty")
        return self._store.search(self._embedder.embed_query(query), k, where)
