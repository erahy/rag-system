"""Reproducible retrieval experiments: one configuration, one corpus, one dataset, one record.

:func:`run_experiment` ingests a corpus directory, chunks it, indexes it with a dense retriever
over the exact in-memory store, evaluates it on a dataset and returns an
:class:`ExperimentRecord`. The record holds everything needed to compare runs and to tell
whether two runs are comparable at all: fingerprints of the corpus and the dataset, the chunking
and embedding configuration, the package version, and the mean and per-query metrics.

Fingerprints are computed from content, not from file bytes or absolute paths, so a checkout
with different line endings (``core.autocrlf``) or in another folder gets the same fingerprint:

- corpus: SHA-256 over each document's path relative to the corpus root and the hash of its
  normalized text, in sorted order;
- dataset: SHA-256 over the canonical JSON of the parsed queries.

Records are appended to a JSON Lines file with :func:`append_record`, one line per run.
"""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rag_system import __version__
from rag_system.chunking import build_chunker
from rag_system.config import ChunkingSettings
from rag_system.embeddings.base import Embedder
from rag_system.evaluation.dataset import EvalQuery
from rag_system.evaluation.retrieval import DEFAULT_K_VALUES, evaluate_retrieval
from rag_system.ingestion import ingest_directory
from rag_system.models import Document
from rag_system.retrieval import DenseRetriever
from rag_system.storage import InMemoryVectorStore

RECORD_SCHEMA_VERSION = 1


class ExperimentError(RuntimeError):
    """The experiment could not run on the given inputs (e.g. a corpus file failed to load)."""


class CorpusFingerprint(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str = Field(description="Corpus directory as given, relative where possible.")
    documents: int
    sha256: str


class DatasetFingerprint(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    queries: int
    sha256: str


class EmbeddingDescription(BaseModel):
    """What produced the vectors. No URLs or keys: records are meant to be committed."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    dimensions: int


class ExperimentRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int = RECORD_SCHEMA_VERSION
    recorded_at: datetime
    rag_system_version: str
    retriever: str
    corpus: CorpusFingerprint
    dataset: DatasetFingerprint
    chunking: ChunkingSettings
    embedding: EmbeddingDescription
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
    embedder: Embedder,
    dataset_path: Path,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> ExperimentRecord:
    """Ingest, chunk, index and evaluate; every corpus file must load.

    Raises:
        ExperimentError: the corpus is not a directory, a file failed to load, or it is empty.
    """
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
    store = InMemoryVectorStore(model_name=embedder.model_name, dimensions=embedder.dimensions)
    retriever = DenseRetriever(embedder, store)
    retriever.index(chunks)
    report = evaluate_retrieval(retriever, dataset, k_values=k_values)

    return ExperimentRecord(
        recorded_at=datetime.now(UTC).replace(microsecond=0),
        rag_system_version=__version__,
        retriever=report.retriever,
        corpus=CorpusFingerprint(
            path=_display_path(corpus_dir),
            documents=len(ingested.documents),
            sha256=corpus_fingerprint(corpus_dir, ingested.documents),
        ),
        dataset=DatasetFingerprint(
            path=_display_path(dataset_path),
            queries=len(dataset),
            sha256=dataset_fingerprint(dataset),
        ),
        chunking=chunking,
        embedding=EmbeddingDescription(
            model_name=embedder.model_name, dimensions=embedder.dimensions
        ),
        chunks=len(chunks),
        k_values=report.k_values,
        mean={name: round(value, 6) for name, value in report.mean.items()},
        per_query={
            q.query_id: {name: round(value, 6) for name, value in q.metrics.items()}
            for q in report.queries
        },
        missed={q.query_id: q.missed for q in report.queries if q.missed},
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
