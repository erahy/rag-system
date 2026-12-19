"""Reproducible retrieval experiments: one configuration, one corpus, one dataset, one record.

:func:`run_experiment` ingests a corpus directory, chunks it, indexes it with the configured
retriever (dense over the exact in-memory store, BM25, or a fusion of both, optionally followed
by a reranker), evaluates it on a dataset and returns an :class:`ExperimentRecord`. The record
holds everything needed to compare runs and to tell whether two runs are comparable at all:
fingerprints of the corpus and the dataset, the chunking, retrieval, reranking and embedding
configuration, the package version, and the mean and per-query metrics.

Fingerprints are computed from content, not from file bytes or absolute paths, so a checkout
with different line endings (``core.autocrlf``) or in another folder gets the same fingerprint:

- corpus: SHA-256 over each document's path relative to the corpus root and the hash of its
  normalized text, in sorted order;
- dataset: SHA-256 over the canonical JSON of the parsed queries.

Records are appended to a JSON Lines file with :func:`append_record`, one line per run. Schema 1
records predate the ``retrieval`` field and load as dense runs, which is what they were. Schema 1
and 2 records predate the ``reranking`` field and load without reranking, which is also what
they were.
"""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

from rag_system import __version__
from rag_system.chunking import build_chunker
from rag_system.config import (
    ChunkingSettings,
    RerankingSettings,
    RetrievalMethod,
    RetrievalSettings,
    StorageSettings,
)
from rag_system.embeddings.base import Embedder
from rag_system.evaluation.dataset import EvalQuery
from rag_system.evaluation.retrieval import DEFAULT_K_VALUES, evaluate_retrieval
from rag_system.ingestion import ingest_directory
from rag_system.models import Chunk, Document
from rag_system.reranking import RerankingRetriever, build_reranker
from rag_system.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
from rag_system.storage import VectorStore, build_store

RECORD_SCHEMA_VERSION = 3


class ExperimentError(RuntimeError):
    """The experiment could not run on the given inputs (e.g. a corpus file failed to load)."""


class CorpusFingerprint(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str = Field(description="Corpus directory as given, relative where possible.")
    documents: int
    sha256: str

    @classmethod
    def of(cls, root: Path, documents: Sequence[Document]) -> Self:
        return cls(
            path=_display_path(root),
            documents=len(documents),
            sha256=corpus_fingerprint(root, documents),
        )


class DatasetFingerprint(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    queries: int
    sha256: str

    @classmethod
    def of(cls, path: Path, dataset: Sequence[EvalQuery]) -> Self:
        return cls(
            path=_display_path(path), queries=len(dataset), sha256=dataset_fingerprint(dataset)
        )


class EmbeddingDescription(BaseModel):
    """What produced the vectors. No URLs or keys: records are meant to be committed."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    dimensions: int

    @classmethod
    def of(cls, embedder: Embedder) -> Self:
        return cls(model_name=embedder.model_name, dimensions=embedder.dimensions)


class ExperimentRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int = RECORD_SCHEMA_VERSION
    recorded_at: datetime
    rag_system_version: str
    retriever: str
    corpus: CorpusFingerprint
    dataset: DatasetFingerprint
    chunking: ChunkingSettings
    retrieval: RetrievalSettings = RetrievalSettings()
    reranking: RerankingSettings | None = Field(
        default=None, description="None when the retriever's results were not reranked."
    )
    embedding: EmbeddingDescription | None = Field(
        description="None when the retriever uses no embeddings (BM25)."
    )
    chunks: int
    k_values: tuple[int, ...]
    mean: dict[str, float]
    per_query: dict[str, dict[str, float]]
    missed: dict[str, tuple[str, ...]] = Field(
        description="Passages not found within the deepest cut-off, per query (only queries "
        "that missed something)."
    )

    def comparable_with(self, other: "ExperimentRecord") -> bool:
        """Same corpus, dataset and cut-offs, so the metrics measure the same thing."""
        return (
            self.corpus.sha256 == other.corpus.sha256
            and self.dataset.sha256 == other.dataset.sha256
            and self.k_values == other.k_values
        )

    def label(self) -> str:
        c = self.chunking
        return f"{self.retriever} {c.strategy.value} size={c.chunk_size} overlap={c.chunk_overlap}"


def corpus_fingerprint(root: Path, documents: Sequence[Document]) -> str:
    entries = sorted(
        (
            Path(document.source).resolve().relative_to(root.resolve()).as_posix(),
            document.content_hash,
        )
        for document in documents
    )
    digest = hashlib.sha256()
    for relative, content_hash in entries:
        digest.update(f"{relative}\0{content_hash}\n".encode())
    return digest.hexdigest()


def dataset_fingerprint(dataset: Sequence[EvalQuery]) -> str:
    canonical = json.dumps(
        [query.model_dump(mode="json") for query in dataset],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def run_experiment(
    corpus_dir: Path,
    dataset: Sequence[EvalQuery],
    *,
    chunking: ChunkingSettings,
    embedder: Embedder | None,
    dataset_path: Path,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    retrieval: RetrievalSettings | None = None,
    reranking: RerankingSettings | None = None,
) -> ExperimentRecord:
    """Ingest, chunk, index and evaluate; every corpus file must load.

    ``retrieval`` defaults to dense. ``embedder`` is required for dense and hybrid retrieval and
    ignored for BM25. ``reranking``, when given, reranks the retriever's candidates.

    Raises:
        ExperimentError: the corpus is not a directory, a file failed to load, or it is empty.
        ValueError: the retrieval method needs an embedder and none was given, or the http
            reranker has no model name.
        RerankingError: a model-backed reranker failed; nothing is recorded.
    """
    retrieval = retrieval or RetrievalSettings()
    if retrieval.uses_embeddings and embedder is None:
        raise ValueError(f"{retrieval.method.value} retrieval needs an embedder")
    if not corpus_dir.is_dir():
        raise ExperimentError(f"{corpus_dir} is not a directory")
    ingested = ingest_directory(corpus_dir)
    if ingested.failures:
        failed = ", ".join(f"{f.path} ({f.error_type})" for f in ingested.failures)
        raise ExperimentError(f"corpus files failed to load: {failed}")
    if not ingested.documents:
        raise ExperimentError(f"{corpus_dir} contains no documents")

    chunker = build_chunker(chunking)
    chunks = [chunk for document in ingested.documents for chunk in chunker.chunk(document)]
    retriever = build_retriever(retrieval, embedder, chunks, reranking)
    try:
        report = evaluate_retrieval(retriever, dataset, k_values=k_values)
    finally:
        if isinstance(retriever, RerankingRetriever):
            retriever.close()
    embedding = (
        EmbeddingDescription.of(embedder)
        if embedder is not None and retrieval.uses_embeddings
        else None
    )

    return ExperimentRecord(
        recorded_at=datetime.now(UTC).replace(microsecond=0),
        rag_system_version=__version__,
        retriever=report.retriever,
        corpus=CorpusFingerprint.of(corpus_dir, ingested.documents),
        dataset=DatasetFingerprint.of(dataset_path, dataset),
        chunking=chunking,
        retrieval=retrieval,
        reranking=reranking,
        embedding=embedding,
        chunks=len(chunks),
        k_values=report.k_values,
        mean={name: round(value, 6) for name, value in report.mean.items()},
        per_query={
            q.query_id: {name: round(value, 6) for name, value in q.metrics.items()}
            for q in report.queries
        },
        missed={q.query_id: q.missed for q in report.queries if q.missed},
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
    :func:`rag_system.corpus_index.index_corpus`) and is searched without embedding them again.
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


def append_record(path: Path, record: ExperimentRecord) -> None:
    """Append ``record`` as one JSON line, creating the file and its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(record.model_dump_json() + "\n")


def load_records(path: Path) -> list[ExperimentRecord]:
    """Read every record of a results file, skipping blank lines."""
    return [
        ExperimentRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _display_path(path: Path) -> str:
    """The path relative to the working directory when it is inside it, else its name only, so
    committed records do not contain absolute local paths."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name
