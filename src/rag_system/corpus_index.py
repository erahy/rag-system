"""A corpus folder turned into a searchable index: ingest, chunk and index in one step.

With a persistent store (ADR 0013), :func:`index_corpus` embeds the corpus into a collection once
and :func:`build_corpus_index` reuses that collection: the files are still read and chunked (cheap,
and needed for citations and BM25), but no chunk is embedded again.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from rag_system.chunking import build_chunker
from rag_system.config import (
    ChunkingSettings,
    RerankingSettings,
    RetrievalMethod,
    RetrievalSettings,
    StorageSettings,
)
from rag_system.embeddings import Embedder
from rag_system.ingestion import IngestFailure, ingest_directory
from rag_system.models import Chunk, Document
from rag_system.reranking import RerankingRetriever, build_reranker
from rag_system.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from rag_system.retrieval.base import Retriever
from rag_system.storage import StorageError, VectorStore, build_store

INDEX_BATCH_SIZE: Final = 256
"""Chunks embedded and stored per transaction by :func:`index_corpus`; an interrupted run keeps
the batches it finished, and the next run skips them."""


class EmptyCorpusError(ValueError):
    """No file in the corpus folder could be loaded. ``failures`` says why for each file."""

    def __init__(self, corpus: Path, failures: list[IngestFailure]) -> None:
        super().__init__(f"{corpus} contains no loadable documents")
        self.failures = failures


class CollectionOutOfDateError(StorageError):
    """A stored collection does not hold exactly the chunks of the corpus as it is now.

    ``missing`` chunks of the corpus are not stored (new or changed files, or never indexed);
    ``extra`` stored chunks are no longer in the corpus (changed or deleted files).
    """

    def __init__(self, missing: int, extra: int, total: int) -> None:
        super().__init__(
            f"the collection is out of date with the corpus: {missing} of its {total} chunks "
            f"are not stored and {extra} stored chunks are no longer in it"
        )
        self.missing = missing
        self.extra = extra


@dataclass(frozen=True)
class CorpusIndex:
    """An indexed corpus. Nothing here changes after it is built, so threads can share it."""

    root: Path
    documents: Mapping[str, Document]
    chunk_count: int
    retriever: Retriever
    failures: list[IngestFailure]
    """Files that could not be loaded and are therefore not searchable."""


@dataclass(frozen=True)
class IndexReport:
    """What :func:`index_corpus` did to the collection."""

    documents: int
    chunks: int
    added: int
    """Chunks embedded and stored by this run."""
    skipped: int
    """Chunks already stored, not embedded again."""
    removed: int
    """Stored chunks that are no longer in the corpus."""
    failures: list[IngestFailure]


def build_corpus_index(
    corpus: Path,
    *,
    chunking: ChunkingSettings,
    retrieval: RetrievalSettings,
    embedder: Embedder | None = None,
    reranking: RerankingSettings | None = None,
    store: VectorStore | None = None,
) -> CorpusIndex:
    """Ingest, chunk and index every file under ``corpus``.

    Without ``store``, dense and hybrid retrieval embed every chunk into an in-memory store.
    With ``store`` (a collection :func:`index_corpus` filled), they search it without embedding
    any chunk; it must hold exactly the corpus's chunks. BM25 ignores ``store``.

    Raises:
        NotADirectoryError: ``corpus`` is not a directory.
        EmptyCorpusError: no file in it could be loaded.
        ValueError: ``retrieval`` needs an embedder and ``embedder`` is ``None``.
        CollectionOutOfDateError: ``store`` does not hold exactly the corpus's chunks.
        EmbeddingError: the embedder failed while indexing.
    """
    ingested = ingest_directory(corpus)
    if not ingested.documents:
        raise EmptyCorpusError(corpus, ingested.failures)
    chunks = _chunk(ingested.documents, chunking)
    dense_store = store if retrieval.uses_embeddings else None
    if dense_store is not None:
        _check_up_to_date(dense_store, chunks)
    return CorpusIndex(
        root=corpus,
        documents={document.id: document for document in ingested.documents},
        chunk_count=len(chunks),
        retriever=build_retriever(retrieval, embedder, chunks, reranking, dense_store),
        failures=ingested.failures,
    )


def build_retriever(
    settings: RetrievalSettings,
    embedder: Embedder | None,
    chunks: Sequence[Chunk],
    reranking: RerankingSettings | None = None,
    store: VectorStore | None = None,
) -> Retriever:
    """Index ``chunks`` with the configured method.

    Dense and hybrid retrieval embed ``chunks`` into a new exact in-memory store, unless ``store``
    is given: it must already hold exactly these chunks (a pgvector collection filled by
    :func:`index_corpus`) and is searched without embedding them again.
    BM25 always indexes ``chunks`` in memory. With ``reranking``, the retriever is wrapped so that
    its candidates are reranked.

    Raises:
        ValueError: the method needs an embedder and ``embedder`` is ``None``.
        EmbeddingMismatchError: ``store`` holds vectors of another model.
    """
    retriever = _first_stage_retriever(settings, embedder, chunks, store)
    if reranking is None:
        return retriever
    return RerankingRetriever(
        retriever, build_reranker(reranking), candidate_depth=reranking.candidate_depth
    )


def _first_stage_retriever(
    settings: RetrievalSettings,
    embedder: Embedder | None,
    chunks: Sequence[Chunk],
    store: VectorStore | None = None,
) -> Retriever:
    dense: DenseRetriever | None = None
    if settings.uses_embeddings:
        if embedder is None:
            raise ValueError(f"{settings.method.value} retrieval needs an embedder")
        if store is None:
            dense = DenseRetriever(embedder, build_store(StorageSettings(), embedder))
            dense.index(chunks)
        else:
            dense = DenseRetriever(embedder, store)
        if settings.method is RetrievalMethod.DENSE:
            return dense

    assert settings.bm25 is not None
    keyword = BM25Retriever(k1=settings.bm25.k1, b=settings.bm25.b)
    keyword.index(chunks)
    if settings.method is RetrievalMethod.BM25:
        return keyword

    assert dense is not None
    assert settings.fusion is not None
    return HybridRetriever(
        [dense, keyword],
        rrf_k=settings.fusion.rrf_k,
        candidate_depth=settings.fusion.candidate_depth,
    )


def index_corpus(
    corpus: Path,
    *,
    chunking: ChunkingSettings,
    embedder: Embedder,
    store: VectorStore,
    batch_size: int = INDEX_BATCH_SIZE,
) -> IndexReport:
    """Bring ``store`` up to date with ``corpus``: embed and add the chunks it lacks, keep the ones
    it holds (by chunk id, without embedding them), and remove the ones no longer in the corpus.

    Files that fail to load are reported in ``failures`` and left out, as :func:`build_corpus_index`
    leaves them out, so the two agree on which chunks the collection should hold.

    Raises:
        NotADirectoryError: ``corpus`` is not a directory.
        EmptyCorpusError: no file in it could be loaded.
        EmbeddingMismatchError: ``store`` is bound to another embedding model.
        EmbeddingError: the embedder failed (batches stored before the failure are kept).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    ingested = ingest_directory(corpus)
    if not ingested.documents:
        raise EmptyCorpusError(corpus, ingested.failures)
    chunks = _chunk(ingested.documents, chunking)
    dense = DenseRetriever(embedder, store)
    stored = store.chunk_ids()
    removed = store.delete(stored - {chunk.id for chunk in chunks})
    missing = [chunk for chunk in chunks if chunk.id not in stored]
    for start in range(0, len(missing), batch_size):
        dense.index(missing[start : start + batch_size])
    return IndexReport(
        documents=len(ingested.documents),
        chunks=len(chunks),
        added=len(missing),
        skipped=len(chunks) - len(missing),
        removed=removed,
        failures=ingested.failures,
    )


def _chunk(documents: Sequence[Document], chunking: ChunkingSettings) -> list[Chunk]:
    chunker = build_chunker(chunking)
    return [chunk for document in documents for chunk in chunker.chunk(document)]


def _check_up_to_date(store: VectorStore, chunks: Sequence[Chunk]) -> None:
    wanted = {chunk.id for chunk in chunks}
    stored = store.chunk_ids()
    if stored != wanted:
        raise CollectionOutOfDateError(
            missing=len(wanted - stored), extra=len(stored - wanted), total=len(wanted)
        )
