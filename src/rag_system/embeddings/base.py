from collections.abc import Sequence
from typing import NamedTuple, Protocol

from rag_system.embeddings.errors import EmbeddingInputError, EmbeddingResponseError
from rag_system.models import Chunk

type Vector = list[float]


class Embedder(Protocol):
    """Turns text into fixed-length vectors.

    ``embed_documents`` returns one vector per input, in input order, each of length
    ``dimensions``. Implementations are synchronous (see ADR 0002).
    """

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class ChunkEmbedding(NamedTuple):
    chunk_id: str
    vector: Vector


def validate_texts(texts: Sequence[str]) -> None:
    if isinstance(texts, str):
        raise EmbeddingInputError("texts must be a sequence of strings, not a single string")
    for position, text in enumerate(texts):
        if not text.strip():
            raise EmbeddingInputError(f"text at position {position} is empty or whitespace-only")


def embed_chunks(embedder: Embedder, chunks: Sequence[Chunk]) -> list[ChunkEmbedding]:
    """Embed chunk texts and pair each vector with its chunk id, in chunk order."""
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    if len(vectors) != len(chunks):
        raise EmbeddingResponseError(
            f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
        )
    return [ChunkEmbedding(chunk.id, vector) for chunk, vector in zip(chunks, vectors, strict=True)]
