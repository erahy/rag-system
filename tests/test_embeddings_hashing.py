import math
import os
import subprocess
import sys

import pytest

from rag_system.embeddings import (
    ChunkEmbedding,
    EmbeddingInputError,
    EmbeddingResponseError,
    HashingEmbedder,
    Vector,
    embed_chunks,
)
from rag_system.embeddings.hashing import tokenize
from rag_system.models import Chunk, Document


def dot(left: Vector, right: Vector) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def test_vectors_have_configured_length_and_unit_norm() -> None:
    embedder = HashingEmbedder(dimensions=64)
    vectors = embedder.embed_documents(["alpha beta gamma", "a much longer text " * 20])
    assert embedder.dimensions == 64
    for vector in vectors:
        assert len(vector) == 64
        assert math.isclose(math.sqrt(dot(vector, vector)), 1.0)


def test_same_text_gives_identical_vectors_and_query_matches_document() -> None:
    embedder = HashingEmbedder()
    first = embedder.embed_documents(["Retrieval augmented generation"])[0]
    assert embedder.embed_documents(["Retrieval augmented generation"])[0] == first
    assert embedder.embed_query("Retrieval augmented generation") == first


def test_vectors_are_identical_across_processes() -> None:
    code = (
        "from rag_system.embeddings import HashingEmbedder;"
        "print(repr(HashingEmbedder(32).embed_query('Deterministic across processes')))"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1
    assert outputs.pop().strip() == repr(
        HashingEmbedder(32).embed_query("Deterministic across processes")
    )


def test_normalization_ignores_case_width_and_punctuation() -> None:
    embedder = HashingEmbedder()
    assert embedder.embed_query("Hello, WORLD!") == embedder.embed_query("hello world")
    assert embedder.embed_query("\uff28\uff45\uff4c\uff4c\uff4f") == embedder.embed_query("hello")
    assert tokenize("Straße  café_2 x-y") == ["strasse", "café_2", "x", "y"]


def test_shared_words_score_higher_than_unrelated_text() -> None:
    embedder = HashingEmbedder(dimensions=512)
    query = embedder.embed_query("vector database storage")
    related, unrelated = embedder.embed_documents(
        ["pgvector is a vector database for storage", "the cat sat on the mat"]
    )
    assert dot(query, related) > dot(query, unrelated)


def test_text_without_word_tokens_maps_to_zero_vector() -> None:
    assert HashingEmbedder(dimensions=8).embed_query("--- ... !!!") == [0.0] * 8


def test_empty_input_list_returns_no_vectors() -> None:
    assert HashingEmbedder().embed_documents([]) == []


@pytest.mark.parametrize("texts", [["ok", ""], ["   \n"]])
def test_blank_texts_are_rejected(texts: list[str]) -> None:
    with pytest.raises(EmbeddingInputError, match="position"):
        HashingEmbedder().embed_documents(texts)


def test_single_string_is_rejected() -> None:
    with pytest.raises(EmbeddingInputError, match="not a single string"):
        HashingEmbedder().embed_documents("not a list")


@pytest.mark.parametrize("dimensions", [0, -1])
def test_dimensions_must_be_positive(dimensions: int) -> None:
    with pytest.raises(ValueError, match="dimensions"):
        HashingEmbedder(dimensions=dimensions)


def test_model_name_includes_dimensions() -> None:
    assert HashingEmbedder(dimensions=128).model_name == "hashing-blake2b-128"


def make_chunks() -> list[Chunk]:
    document = Document.create(
        source="/docs/a.md", media_type="text/markdown", text="First part. Second part."
    )
    return [
        Chunk.from_span(document, index=0, start=0, end=11),
        Chunk.from_span(document, index=1, start=12, end=24),
    ]


def test_embed_chunks_pairs_ids_with_vectors_in_order() -> None:
    embedder = HashingEmbedder(dimensions=16)
    chunks = make_chunks()

    result = embed_chunks(embedder, chunks)

    assert result == [
        ChunkEmbedding(chunks[0].id, embedder.embed_query("First part.")),
        ChunkEmbedding(chunks[1].id, embedder.embed_query("Second part.")),
    ]


def test_embed_chunks_rejects_wrong_vector_count() -> None:
    class ShortEmbedder(HashingEmbedder):
        def embed_documents(self, texts: object) -> list[Vector]:
            return [[0.0] * self.dimensions]

    with pytest.raises(EmbeddingResponseError, match="1 vectors for 2 chunks"):
        embed_chunks(ShortEmbedder(dimensions=4), make_chunks())
