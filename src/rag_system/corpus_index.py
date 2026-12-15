"""A corpus folder turned into a searchable index: ingest, chunk and index in one step."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from rag_system.chunking import build_chunker
from rag_system.config import ChunkingSettings, RerankingSettings, RetrievalSettings
from rag_system.embeddings import Embedder
from rag_system.evaluation.experiment import build_retriever
from rag_system.ingestion import IngestFailure, ingest_directory
from rag_system.models import Document
from rag_system.retrieval.base import Retriever


class EmptyCorpusError(ValueError):
    """No file in the corpus folder could be loaded. ``failures`` says why for each file."""

    def __init__(self, corpus: Path, failures: list[IngestFailure]) -> None:
        super().__init__(f"{corpus} contains no loadable documents")
        self.failures = failures


@dataclass(frozen=True)
class CorpusIndex:
    """An indexed corpus. Nothing here changes after it is built, so threads can share it."""

    root: Path
    documents: Mapping[str, Document]
    chunk_count: int
    retriever: Retriever
    failures: list[IngestFailure]
    """Files that could not be loaded and are therefore not searchable."""


def build_corpus_index(
    corpus: Path,
    *,
    chunking: ChunkingSettings,
    retrieval: RetrievalSettings,
    embedder: Embedder | None = None,
    reranking: RerankingSettings | None = None,
) -> CorpusIndex:
    """Ingest, chunk and index every file under ``corpus``.

    Raises:
        NotADirectoryError: ``corpus`` is not a directory.
        EmptyCorpusError: no file in it could be loaded.
        ValueError: ``retrieval`` needs an embedder and ``embedder`` is ``None``.
        EmbeddingError: the embedder failed while indexing.
    """
    ingested = ingest_directory(corpus)
    if not ingested.documents:
        raise EmptyCorpusError(corpus, ingested.failures)
    chunker = build_chunker(chunking)
    chunks = [chunk for document in ingested.documents for chunk in chunker.chunk(document)]
    return CorpusIndex(
        root=corpus,
        documents={document.id: document for document in ingested.documents},
        chunk_count=len(chunks),
        retriever=build_retriever(retrieval, embedder, chunks, reranking),
        failures=ingested.failures,
    )
