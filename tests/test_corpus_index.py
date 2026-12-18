"""Index a corpus into a store once and reuse it (the in-memory store stands in for pgvector)."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from rag_system.config import ChunkingSettings, RetrievalMethod, RetrievalSettings
from rag_system.corpus_index import (
    CollectionOutOfDateError,
    EmptyCorpusError,
    build_corpus_index,
    index_corpus,
)
from rag_system.embeddings import HashingEmbedder, Vector
from rag_system.storage import EmbeddingMismatchError, InMemoryVectorStore

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"
CHUNKING = ChunkingSettings(strategy="markdown", chunk_size=300, chunk_overlap=50)
DENSE = RetrievalSettings(method=RetrievalMethod.DENSE)


class CountingEmbedder(HashingEmbedder):
    """The hashing embedder, counting the document texts it embeds."""

    def __init__(self, dimensions: int = 64) -> None:
        super().__init__(dimensions)
        self.documents_embedded = 0

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.documents_embedded += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return Path(shutil.copytree(CORPUS, tmp_path / "corpus"))


def store_for(embedder: HashingEmbedder) -> InMemoryVectorStore:
    return InMemoryVectorStore(model_name=embedder.model_name, dimensions=embedder.dimensions)


def test_first_run_adds_every_chunk_and_a_rerun_embeds_nothing(corpus: Path) -> None:
    embedder = CountingEmbedder()
    store = store_for(embedder)

    first = index_corpus(corpus, chunking=CHUNKING, embedder=embedder, store=store, batch_size=7)
    assert (first.documents, first.added, first.skipped, first.removed) == (7, first.chunks, 0, 0)
    assert len(store) == first.chunks == embedder.documents_embedded > 7

    second = index_corpus(corpus, chunking=CHUNKING, embedder=embedder, store=store)
    assert (second.added, second.skipped, second.removed) == (0, first.chunks, 0)
    assert embedder.documents_embedded == first.chunks


def test_changed_and_deleted_files_are_brought_up_to_date(corpus: Path) -> None:
    embedder = CountingEmbedder()
    store = store_for(embedder)
    first = index_corpus(corpus, chunking=CHUNKING, embedder=embedder, store=store)
    files = sorted(corpus.iterdir())
    files[0].unlink()
    files[1].write_text("# Replaced\n\nThe whole file is new.\n", encoding="utf-8")

    report = index_corpus(corpus, chunking=CHUNKING, embedder=embedder, store=store)

    assert report.added == 1
    assert report.removed == first.chunks - report.skipped
    assert len(store) == report.chunks == report.skipped + 1
    build_corpus_index(corpus, chunking=CHUNKING, retrieval=DENSE, embedder=embedder, store=store)


def test_index_reuses_the_store_without_embedding_chunks(corpus: Path) -> None:
    embedder = CountingEmbedder()
    store = store_for(embedder)
    report = index_corpus(corpus, chunking=CHUNKING, embedder=embedder, store=store)
    in_memory = build_corpus_index(
        corpus, chunking=CHUNKING, retrieval=DENSE, embedder=HashingEmbedder(64)
    )

    reused = build_corpus_index(
        corpus, chunking=CHUNKING, retrieval=DENSE, embedder=embedder, store=store
    )

    assert embedder.documents_embedded == report.chunks
    assert reused.chunk_count == report.chunks
    query = "what happens when a worker dies"
    assert reused.retriever.retrieve(query, 5) == in_memory.retriever.retrieve(query, 5)


def test_hybrid_reads_dense_vectors_from_the_store_and_keeps_bm25_in_memory(corpus: Path) -> None:
    embedder = CountingEmbedder()
    store = store_for(embedder)
    report = index_corpus(corpus, chunking=CHUNKING, embedder=embedder, store=store)
    hybrid = RetrievalSettings(method=RetrievalMethod.HYBRID)

    index = build_corpus_index(
        corpus, chunking=CHUNKING, retrieval=hybrid, embedder=embedder, store=store
    )

    assert embedder.documents_embedded == report.chunks
    assert index.retriever.retrieve("worker lease", 3)


def test_bm25_ignores_the_store(corpus: Path) -> None:
    embedder = HashingEmbedder(64)
    bm25 = RetrievalSettings(method=RetrievalMethod.BM25)
    index = build_corpus_index(corpus, chunking=CHUNKING, retrieval=bm25, store=store_for(embedder))
    assert index.retriever.name.startswith("bm25")


@pytest.mark.parametrize("change", ["empty store", "changed file", "other chunking"])
def test_an_out_of_date_store_is_refused(corpus: Path, change: str) -> None:
    embedder = HashingEmbedder(64)
    store = store_for(embedder)
    chunking = CHUNKING
    if change != "empty store":
        index_corpus(corpus, chunking=CHUNKING, embedder=embedder, store=store)
    if change == "changed file":
        (corpus / "extra.md").write_text("# New\n\nA new file.\n", encoding="utf-8")
    if change == "other chunking":
        chunking = ChunkingSettings(strategy="recursive", chunk_size=1000, chunk_overlap=150)

    with pytest.raises(CollectionOutOfDateError, match="out of date") as caught:
        build_corpus_index(
            corpus, chunking=chunking, retrieval=DENSE, embedder=embedder, store=store
        )
    assert caught.value.missing > 0


def test_index_refuses_a_store_of_another_model(corpus: Path) -> None:
    with pytest.raises(EmbeddingMismatchError):
        index_corpus(
            corpus,
            chunking=CHUNKING,
            embedder=HashingEmbedder(32),
            store=store_for(HashingEmbedder(64)),
        )


def test_index_of_a_corpus_without_loadable_files(tmp_path: Path) -> None:
    (tmp_path / "data.xyz").write_text("x", encoding="utf-8")
    embedder = HashingEmbedder(8)
    with pytest.raises(EmptyCorpusError):
        index_corpus(tmp_path, chunking=CHUNKING, embedder=embedder, store=store_for(embedder))


def test_batch_size_must_be_positive(corpus: Path) -> None:
    embedder = HashingEmbedder(8)
    with pytest.raises(ValueError, match="batch_size"):
        index_corpus(
            corpus, chunking=CHUNKING, embedder=embedder, store=store_for(embedder), batch_size=0
        )
