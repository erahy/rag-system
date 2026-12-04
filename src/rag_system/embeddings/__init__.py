"""Embedding providers behind one ``Embedder`` protocol."""

from rag_system.embeddings.base import ChunkEmbedding, Embedder, Vector, embed_chunks
from rag_system.embeddings.errors import (
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
)
from rag_system.embeddings.factory import build_embedder
from rag_system.embeddings.hashing import HashingEmbedder
from rag_system.embeddings.openai_compatible import OpenAICompatibleEmbedder

__all__ = [
    "ChunkEmbedding",
    "Embedder",
    "EmbeddingError",
    "EmbeddingInputError",
    "EmbeddingProviderError",
    "EmbeddingResponseError",
    "HashingEmbedder",
    "OpenAICompatibleEmbedder",
    "Vector",
    "build_embedder",
    "embed_chunks",
]
