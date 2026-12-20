"""In-memory vector store and baseline dense retrieval."""

import math

import pytest

from rag_system.embeddings import HashingEmbedder
from rag_system.models import Chunk, Document
from rag_system.retrieval import DenseRetriever
from rag_system.storage import EmbeddingMismatchError, InMemoryVectorStore


def chunks_of(*texts: str, source: str = "doc.txt", **metadata: str) -> list[Chunk]:
    document = Document.create(source=source, media_type="text/plain", text="\n".join(texts))
    chunks: list[Chunk] = []
    start = 0
    for index, text in enumerate(texts):
        chunks.append(
            Chunk.from_span(
                document, index=index, start=start, end=start + len(text), metadata=metadata
            )
        )
        start += len(text) + 1
    return chunks


def store(dimensions: int = 3) -> InMemoryVectorStore:
    return InMemoryVectorStore(model_name="test-model", dimensions=dimensions)


class TestInMemoryVectorStore:
    def test_returns_nearest_by_cosine_best_first(self) -> None:
        first, second, third = chunks_of("x axis", "y axis", "diagonal")
        vectors = store()
        vectors.add([first, second, third], [[2, 0, 0], [0, 5, 0], [1, 1, 0]])

        hits = vectors.search([1, 0.1, 0], k=2)
        assert [hit.chunk for hit in hits] == [first, third]
        assert hits[0].score == pytest.approx(1 / math.sqrt(1.01))
        assert hits[1].score == pytest.approx(1.1 / math.sqrt(2 * 1.01))

    def test_upsert_by_chunk_id_is_idempotent(self) -> None:
        [chunk] = chunks_of("only")
        vectors = store()
        vectors.add([chunk], [[1, 0, 0]])
        vectors.add([chunk], [[0, 1, 0]])
        assert len(vectors) == 1
        [hit] = vectors.search([0, 1, 0], k=5)
        assert hit.score == pytest.approx(1.0)

    def test_ties_are_ordered_by_text_then_offset_whatever_the_index_order(self) -> None:
        chunks = chunks_of("one", "two", "three", "one")
        for order in (chunks, chunks[::-1]):
            vectors = store()
            vectors.add(order, [[1, 0, 0]] * 4)
            hits = vectors.search([1, 0, 0], k=4)
            assert [(hit.chunk.text, hit.chunk.start) for hit in hits] == [
                ("one", 0),
                ("one", 14),
                ("three", 8),
                ("two", 4),
            ]

    def test_tie_order_does_not_depend_on_the_source_path(self) -> None:
        orders = []
        for source in ("/home/runner/work/doc.txt", "C:/Users/someone/doc.txt"):
            chunks = chunks_of("gamma", "alpha", "beta", source=source)
            vectors = store()
            vectors.add(chunks, [[1, 0, 0]] * 3)
            orders.append([hit.chunk.text for hit in vectors.search([1, 0, 0], k=3)])
        assert orders == [["alpha", "beta", "gamma"]] * 2

    def test_metadata_filter_and_document_id(self) -> None:
        manual = chunks_of("install guide", source="a.md", kind="manual")
        notes = chunks_of("install notes", source="b.md", kind="notes")
        vectors = store()
        vectors.add([*manual, *notes], [[1, 0, 0], [1, 0, 0]])

        assert [h.chunk for h in vectors.search([1, 0, 0], 5, {"kind": "notes"})] == notes
        by_doc = vectors.search([1, 0, 0], 5, {"document_id": manual[0].document_id})
        assert [h.chunk for h in by_doc] == manual
        assert vectors.search([1, 0, 0], 5, {"missing_key": "x"}) == []

    def test_a_set_of_document_ids_matches_any_of_them(self) -> None:
        a, b, c = (chunks_of("same text", source=name) for name in ("a.md", "b.md", "c.md"))
        vectors = store()
        vectors.add([*a, *b, *c], [[1, 0, 0]] * 3)

        wanted = frozenset({a[0].document_id, c[0].document_id, "unknown"})
        hits = vectors.search([1, 0, 0], 5, {"document_id": wanted})
        assert {hit.chunk.document_id for hit in hits} == {a[0].document_id, c[0].document_id}
        assert vectors.search([1, 0, 0], 5, {"document_id": frozenset()}) == []

    def test_zero_query_matches_nothing_and_zero_vectors_score_zero(self) -> None:
        stored, empty = chunks_of("word", "other")
        vectors = store()
        vectors.add([stored, empty], [[1, 0, 0], [0, 0, 0]])
        assert vectors.search([0, 0, 0], k=3) == []
        hits = vectors.search([1, 0, 0], k=3)
        assert [(h.chunk, h.score) for h in hits] == [(stored, 1.0), (empty, 0.0)]

    def test_rejects_wrong_dimensions_and_bad_arguments(self) -> None:
        [chunk] = chunks_of("x")
        vectors = store()
        with pytest.raises(EmbeddingMismatchError, match="2 dimensions"):
            vectors.add([chunk], [[1, 0]])
        with pytest.raises(EmbeddingMismatchError):
            vectors.search([1, 0, 0, 0], k=1)
        with pytest.raises(ValueError, match="1 chunks but 0 vectors"):
            vectors.add([chunk], [])
        with pytest.raises(ValueError, match="k must be positive"):
            vectors.search([1, 0, 0], k=0)
        with pytest.raises(ValueError, match="dimensions"):
            InMemoryVectorStore(model_name="m", dimensions=0)


class TestDenseRetriever:
    def test_indexes_chunks_and_ranks_shared_words_first(self) -> None:
        embedder = HashingEmbedder(dimensions=256)
        retriever = DenseRetriever(
            embedder,
            InMemoryVectorStore(model_name=embedder.model_name, dimensions=embedder.dimensions),
        )
        chunks = chunks_of(
            "Install Python with Homebrew on macOS.",
            "Use the system package manager on Linux.",
            "Run the ingest command on a folder.",
        )
        assert retriever.index(chunks) == 3
        assert retriever.index([]) == 0

        hits = retriever.retrieve("homebrew macos install", k=2)
        assert hits[0].chunk == chunks[0]
        assert len(hits) == 2
        assert retriever.name == f"dense:{embedder.model_name}"

    def test_refuses_a_store_built_for_another_model(self) -> None:
        embedder = HashingEmbedder(dimensions=64)
        with pytest.raises(EmbeddingMismatchError, match="does not match"):
            DenseRetriever(embedder, InMemoryVectorStore(model_name="other", dimensions=64))
        with pytest.raises(EmbeddingMismatchError):
            DenseRetriever(
                embedder, InMemoryVectorStore(model_name=embedder.model_name, dimensions=32)
            )

    def test_empty_query_is_rejected(self) -> None:
        embedder = HashingEmbedder(dimensions=8)
        retriever = DenseRetriever(
            embedder, InMemoryVectorStore(model_name=embedder.model_name, dimensions=8)
        )
        with pytest.raises(ValueError, match="query"):
            retriever.retrieve("  ", k=1)
