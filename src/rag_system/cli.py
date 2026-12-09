"""Command-line entry point.

- ``python -m rag_system ingest <path>``: load and chunk files, print counts and failures.
- ``python -m rag_system evaluate <corpus> <dataset>``: run one retrieval experiment (dense, BM25
  or hybrid), print its metrics and optionally append the record to a results file.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from rag_system.chunking import build_chunker
from rag_system.config import (
    ChunkingSettings,
    ChunkingStrategy,
    RetrievalMethod,
    RetrievalSettings,
    Settings,
)
from rag_system.embeddings import build_embedder
from rag_system.embeddings.errors import EmbeddingError
from rag_system.evaluation import (
    DatasetError,
    ExperimentError,
    ExperimentRecord,
    append_record,
    load_dataset,
    run_experiment,
)
from rag_system.evaluation.retrieval import DEFAULT_K_VALUES
from rag_system.ingestion import ingest_path

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_USAGE = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag_system", description="RAG system tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser(
        "ingest",
        help="Load and chunk a file or directory, then print counts and failures.",
        description="Exits with code 1 if any file failed to ingest.",
    )
    ingest.add_argument("path", type=Path, help="File or directory to ingest.")
    _add_chunking_options(ingest)

    evaluate = commands.add_parser(
        "evaluate",
        help="Run a retrieval experiment on a corpus and a JSONL dataset; print the metrics.",
        description=(
            "Ingests every file in CORPUS (all must load), chunks and indexes it with the chosen "
            "retriever and scores the DATASET queries. Dense retrieval uses the configured "
            "embedder (RAG_EMBEDDINGS__*) and the exact in-memory store; hybrid fuses dense and "
            "BM25 rankings with reciprocal rank fusion."
        ),
    )
    evaluate.add_argument("corpus", type=Path, help="Directory of documents to index.")
    evaluate.add_argument("dataset", type=Path, help="JSONL file of judged queries.")
    _add_chunking_options(evaluate)
    evaluate.add_argument(
        "--retriever",
        choices=[method.value for method in RetrievalMethod],
        default=RetrievalMethod.DENSE.value,
        help="Retrieval method (default: %(default)s).",
    )
    evaluate.add_argument("--bm25-k1", type=float, help="BM25 k1 (bm25 and hybrid; default 1.2).")
    evaluate.add_argument("--bm25-b", type=float, help="BM25 b (bm25 and hybrid; default 0.75).")
    evaluate.add_argument("--rrf-k", type=int, help="RRF rank offset (hybrid; default 60).")
    evaluate.add_argument(
        "--candidate-depth",
        type=int,
        help="Results each retriever contributes before fusion (hybrid; default 50).",
    )
    evaluate.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=list(DEFAULT_K_VALUES),
        help="Cut-offs to score (default: %(default)s).",
    )
    evaluate.add_argument(
        "--output", type=Path, help="Append the experiment record to this JSONL file."
    )
    return parser


def _add_chunking_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--strategy",
        choices=[strategy.value for strategy in ChunkingStrategy],
        help="Chunking strategy (default from RAG_CHUNKING__STRATEGY).",
    )
    command.add_argument("--chunk-size", type=int, help="Maximum chunk length in characters.")
    command.add_argument("--chunk-overlap", type=int, help="Overlap between chunks in characters.")


def _chunking_settings(args: argparse.Namespace) -> ChunkingSettings:
    values = Settings().chunking.model_dump()
    overrides = {
        "strategy": args.strategy,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }
    values.update({key: value for key, value in overrides.items() if value is not None})
    return ChunkingSettings.model_validate(values)


def _retrieval_settings(args: argparse.Namespace) -> RetrievalSettings:
    values: dict[str, object] = {"method": args.retriever}
    groups = {
        "bm25": {"k1": args.bm25_k1, "b": args.bm25_b},
        "fusion": {"rrf_k": args.rrf_k, "candidate_depth": args.candidate_depth},
    }
    for group, options in groups.items():
        given = {key: value for key, value in options.items() if value is not None}
        if given:
            values[group] = given
    return RetrievalSettings.model_validate(values)


def _ingest(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    path: Path = args.path
    if not path.exists():
        print(f"error: {path} does not exist", file=err)
        return EXIT_USAGE
    try:
        settings = _chunking_settings(args)
    except ValidationError as exc:
        print(f"error: invalid chunking settings:\n{exc}", file=err)
        return EXIT_USAGE

    chunker = build_chunker(settings)
    result = ingest_path(path)
    print(
        f"strategy={settings.strategy.value} chunk_size={settings.chunk_size} "
        f"chunk_overlap={settings.chunk_overlap}",
        file=out,
    )
    total_chunks = 0
    for document in result.documents:
        chunks = chunker.chunk(document)
        total_chunks += len(chunks)
        print(
            f"  {document.source}  [{document.media_type}]  "
            f"{len(document.text)} chars  {len(chunks)} chunks",
            file=out,
        )
    print(
        f"documents: {len(result.documents)}  chunks: {total_chunks}  "
        f"failures: {len(result.failures)}",
        file=out,
    )
    for failure in result.failures:
        print(f"  FAILED {failure.path}: {failure.error_type}: {failure.message}", file=out)
    return EXIT_FAILURES if result.failures else EXIT_OK


def _evaluate(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        chunking = _chunking_settings(args)
        retrieval = _retrieval_settings(args)
        embedding_settings = Settings().embeddings
    except ValidationError as exc:
        print(f"error: invalid settings:\n{exc}", file=err)
        return EXIT_USAGE
    if any(k < 1 for k in args.k):
        print("error: --k values must be positive", file=err)
        return EXIT_USAGE
    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_USAGE

    embedder = build_embedder(embedding_settings) if retrieval.uses_embeddings else None
    try:
        record = run_experiment(
            args.corpus,
            dataset,
            chunking=chunking,
            embedder=embedder,
            dataset_path=args.dataset,
            k_values=args.k,
            retrieval=retrieval,
        )
    except ExperimentError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_USAGE
    except EmbeddingError as exc:
        print(f"error: embedding failed: {exc}", file=err)
        return EXIT_FAILURES
    finally:
        close = getattr(embedder, "close", None)
        if callable(close):
            close()

    _print_record(record, out)
    if args.output is not None:
        append_record(args.output, record)
        print(f"appended to {args.output}", file=out)
    return EXIT_OK


def _print_record(record: ExperimentRecord, out: TextIO) -> None:
    print(record.label(), file=out)
    print(
        f"corpus {record.corpus.path}: {record.corpus.documents} documents, "
        f"{record.chunks} chunks, sha256 {record.corpus.sha256[:12]}",
        file=out,
    )
    print(
        f"dataset {record.dataset.path}: {record.dataset.queries} queries, "
        f"sha256 {record.dataset.sha256[:12]}",
        file=out,
    )
    names = [f"{m}@{k}" for m in ("recall", "precision", "ndcg") for k in record.k_values]
    for name in [*names, "mrr"]:
        print(f"  {name:<14} {record.mean[name]:.3f}", file=out)
    if record.missed:
        print(f"queries with missed passages: {len(record.missed)}", file=out)


def main(
    argv: Sequence[str] | None = None, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    args = _parser().parse_args(argv)
    if args.command == "ingest":
        return _ingest(args, out or sys.stdout, err or sys.stderr)
    if args.command == "evaluate":
        return _evaluate(args, out or sys.stdout, err or sys.stderr)
    raise AssertionError(f"unhandled command {args.command!r}")
