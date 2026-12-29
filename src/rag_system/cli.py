"""Command-line entry point.

- ``python -m rag_system demo``: show retrieval, citations and scoring on the committed benchmark
  with prepared answers, without a model server.
- ``python -m rag_system ingest <path>``: load and chunk files, print counts and failures.
- ``python -m rag_system evaluate <corpus> <dataset>``: run one retrieval experiment (dense, BM25
  or hybrid, optionally reranked), print its metrics and optionally append the record to a
  results file.
- ``python -m rag_system compare <results> [BASELINE CANDIDATE]``: list the rows of a results
  file, or show which queries one recorded run ranks better or worse than another.
- ``python -m rag_system ask <corpus> "<question>"``: retrieve (and optionally rerank) passages
  from a corpus, ask the configured chat model (``RAG_GENERATION__*``) and print the answer with
  numbered citations.
- ``python -m rag_system evaluate-answers <corpus> <dataset>``: ask the chat model every query of
  a judged dataset and score the citations against the judged evidence; ``--judge`` also has a
  model grade groundedness and relevance. A run that loses its server
  part-way, or is stopped with Ctrl+C, still prints and writes what it scored, marked as partial;
  ``--resume`` continues such a partial report instead of starting again.
- ``python -m rag_system serve <corpus>``: index a corpus once and serve ``/health``, ``/search``
  and ``/ask`` over HTTP until interrupted, logging JSON lines to stderr.
- ``python -m rag_system index <corpus>``: embed a corpus into the pgvector collection that
  ``RAG_STORAGE__*`` names, skipping chunks it already holds, so that ``ask``, ``evaluate-answers``
  and ``serve`` with dense or hybrid retrieval reuse it instead of embedding the corpus again.
"""

import argparse
import io
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import uvicorn
from pydantic import ValidationError

from rag_system import __version__
from rag_system.api import create_app
from rag_system.chunking import build_chunker
from rag_system.config import (
    ChunkingSettings,
    ChunkingStrategy,
    GenerationSettings,
    RerankerProvider,
    RerankingSettings,
    RetrievalMethod,
    RetrievalSettings,
    Settings,
    StorageBackend,
    StorageSettings,
    check_collection_name,
)
from rag_system.corpus_index import (
    CollectionOutOfDateError,
    CorpusIndex,
    EmptyCorpusError,
    IndexReport,
    build_corpus_index,
    index_corpus,
)
from rag_system.demo import DEFAULT_BENCHMARK, run_demo
from rag_system.embeddings import Embedder, build_embedder
from rag_system.embeddings.errors import EmbeddingError
from rag_system.evaluation import (
    AnswerReport,
    AnswerRun,
    AnswerRunError,
    AnswerRunInterrupted,
    AnswerRunStoppedError,
    DatasetError,
    EvalQuery,
    ExperimentError,
    ExperimentRecord,
    JudgeUnavailableError,
    NotComparableError,
    QueryComparison,
    ResumeMismatchError,
    append_record,
    compare_records,
    evaluate_answers,
    load_dataset,
    load_records,
    run_experiment,
    summarize,
)
from rag_system.evaluation.experiment import (
    CorpusFingerprint,
    DatasetFingerprint,
    EmbeddingDescription,
)
from rag_system.evaluation.retrieval import DEFAULT_K_VALUES
from rag_system.generation import (
    Answer,
    ChatModel,
    ChatProviderError,
    GenerationError,
    build_chat_model,
    build_judge_model,
    generate_answer,
)
from rag_system.ingestion import ingest_path
from rag_system.observability import configure_json_logging
from rag_system.reranking import RerankingError
from rag_system.retrieval import Retriever
from rag_system.storage import (
    ChunkingMismatchError,
    EmbeddingMismatchError,
    StorageError,
    StorageUnavailableError,
    VectorStore,
    build_store,
)

if TYPE_CHECKING:
    from rag_system.storage.pgvector import CollectionInfo

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_USAGE = 2
EXIT_NO_MODEL = 2
"""``ask``, ``evaluate-answers``: no chat model configured, or its server is unreachable."""
EXIT_NO_STORE = 2
"""pgvector backend: the database is unreachable, or the collection was built for another
embedding model or chunking, or is out of date with the corpus."""
EXIT_INTERRUPTED = 130
"""Ctrl+C. ``evaluate-answers`` first prints and writes what it had scored."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag_system", description="RAG system tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "demo",
        help="Show retrieval, citations and scoring on the benchmark, without a model server.",
        description=(
            "Compares the retrieval methods on one benchmark question and on the whole benchmark, "
            "then scores two answers written in advance (no language model). The output is fixed: "
            "RAG_* settings are ignored."
        ),
    )
    demo.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        metavar="DIR",
        help="Folder with the Driftwood v2 corpus/ and queries.jsonl (default: %(default)s, "
        "relative to the repository).",
    )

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
            "BM25 rankings with reciprocal rank fusion. --reranker reorders the retriever's top "
            "candidates before scoring."
        ),
    )
    evaluate.add_argument("corpus", type=Path, help="Directory of documents to index.")
    evaluate.add_argument("dataset", type=Path, help="JSONL file of judged queries.")
    _add_chunking_options(evaluate)
    _add_retrieval_options(evaluate, default=RetrievalMethod.DENSE)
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

    compare = commands.add_parser(
        "compare",
        help="Compare two recorded retrieval runs query by query.",
        description=(
            "Reads RESULTS, written by evaluate --output. Without row numbers it lists the rows. "
            "With two it counts the queries whose first relevant chunk the CANDIDATE row ranks "
            "higher (better) or lower (worse) than the BASELINE row, and lists them. Nothing is "
            "run again. Both rows need the same corpus, dataset and cut-offs."
        ),
    )
    compare.add_argument("results", type=Path, metavar="RESULTS", help="JSONL results file.")
    compare.add_argument("baseline", type=int, nargs="?", metavar="BASELINE", help="Row number.")
    compare.add_argument("candidate", type=int, nargs="?", metavar="CANDIDATE", help="Row number.")
    compare.add_argument(
        "--group",
        action="append",
        default=[],
        metavar="PREFIX",
        help="Also count the queries whose id starts with PREFIX (repeatable).",
    )

    ask = commands.add_parser(
        "ask",
        help="Answer a question from a corpus with the configured chat model, with citations.",
        description=(
            "Ingests every file in CORPUS, retrieves the top passages for QUESTION (BM25 by "
            "default, optionally reranked with --reranker) and asks the chat model configured "
            "by RAG_GENERATION__* (an OpenAI-compatible server such as Ollama) to answer from "
            "them with [n] citations. "
            "Exits with code 2 if no chat model is configured or its server cannot be reached."
        ),
    )
    ask.add_argument("corpus", type=Path, help="Directory of documents to answer from.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument(
        "--filter",
        action="append",
        type=_filter_condition,
        default=[],
        metavar="KEY=VALUE",
        dest="filters",
        help="Answer only from passages where KEY is exactly VALUE: source (as shown in "
        "citations), title, media_type, document_id, or chunk metadata such as heading_path. "
        "Repeat to narrow further.",
    )
    _add_chunking_options(ask)
    _add_retrieval_options(ask, default=RetrievalMethod.BM25)
    _add_generation_options(ask)

    answers = commands.add_parser(
        "evaluate-answers",
        help="Ask the chat model every query of a JSONL dataset and score its citations.",
        description=(
            "Answers every DATASET query from CORPUS like ask does, then compares the cited "
            "passages with the query's judged evidence. Those scores say whether an answer cites "
            "the right passages, not whether its wording is right; --judge adds a model's opinion "
            "on that. Exits with code 1 if any query failed or was left unjudged and 2 if no chat "
            "model is configured or its server cannot be reached."
        ),
    )
    answers.add_argument("corpus", type=Path, help="Directory of documents to answer from.")
    answers.add_argument("dataset", type=Path, help="JSONL file of judged queries.")
    _add_chunking_options(answers)
    _add_retrieval_options(answers, default=RetrievalMethod.BM25)
    _add_generation_options(answers)
    answers.add_argument(
        "--output", type=Path, help="Write the full report, answers included, to this JSON file."
    )
    answers.add_argument(
        "--judge",
        action="store_true",
        help="Also ask RAG_GENERATION__JUDGE_MODEL (default: the chat model itself) whether each "
        "sentence is supported by the passages and the answer addresses the question. One more "
        "request per answer.",
    )
    answers.add_argument(
        "--resume",
        type=Path,
        metavar="REPORT",
        help="Continue the partial report in this JSON file (written by --output after a stop or "
        "Ctrl+C): keep its answers and ask only the rest. Corpus, dataset, model and settings "
        "must be the same. It may be the --output file.",
    )

    serve = commands.add_parser(
        "serve",
        help="Index a corpus and serve /health, /search and /ask over HTTP.",
        description=(
            "Indexes every file in CORPUS once, then serves it until interrupted; restart to "
            "pick up changed files. There is no authentication, so it listens on 127.0.0.1 "
            "unless --host says otherwise. Without RAG_GENERATION__MODEL the service is "
            "search-only and /ask answers 503. Logs are JSON lines on stderr."
        ),
    )
    serve.add_argument("corpus", type=Path, help="Directory of documents to serve.")
    _add_chunking_options(serve)
    _add_retrieval_options(serve, default=RetrievalMethod.BM25)
    serve.add_argument("--host", default="127.0.0.1", help="Address (default: %(default)s).")
    serve.add_argument("--port", type=int, default=8000, help="Port (default: %(default)s).")

    index = commands.add_parser(
        "index",
        help="Embed a corpus into the pgvector collection once, for ask and serve to reuse.",
        description=(
            "Needs RAG_STORAGE__BACKEND=pgvector and RAG_STORAGE__DATABASE_URL. Ingests and chunks "
            "every file in CORPUS, embeds only the chunks the collection (RAG_STORAGE__COLLECTION) "
            "does not hold yet, and removes stored chunks that are no longer in the corpus, so a "
            "re-run after no change embeds nothing. A collection is bound to one embedding model "
            "and one chunking; other settings are refused (use another collection). ask, "
            "evaluate-answers and serve then read dense vectors from it; BM25 stays in memory."
        ),
    )
    index.add_argument("corpus", type=Path, help="Directory of documents to index.")
    _add_chunking_options(index)

    collections = commands.add_parser(
        "collections",
        help="List the pgvector collections, or drop one.",
        description=(
            "Needs RAG_STORAGE__BACKEND=pgvector and RAG_STORAGE__DATABASE_URL. Without options, "
            "lists every collection with its chunk count, embedding model and chunking; the one "
            "RAG_STORAGE__COLLECTION selects is marked with *. --drop NAME deletes a collection "
            "and its vectors, which index can rebuild from the corpus; it only says what it would "
            "delete unless --yes is given too."
        ),
    )
    collections.add_argument("--drop", metavar="NAME", help="Collection to delete.")
    collections.add_argument(
        "--yes", action="store_true", help="Confirm --drop: delete without asking again."
    )
    return parser


def _filter_condition(text: str) -> tuple[str, str]:
    key, separator, value = text.partition("=")
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key.strip(), value


def _add_generation_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--top-k", type=int, help="Passages to retrieve (default from RAG_GENERATION__TOP_K)."
    )
    command.add_argument(
        "--context-chars",
        type=int,
        help="Context budget in characters (default from RAG_GENERATION__CONTEXT_CHAR_BUDGET).",
    )


def _add_retrieval_options(command: argparse.ArgumentParser, *, default: RetrievalMethod) -> None:
    command.add_argument(
        "--retriever",
        choices=[method.value for method in RetrievalMethod],
        default=default.value,
        help="Retrieval method (default: %(default)s).",
    )
    command.add_argument("--bm25-k1", type=float, help="BM25 k1 (bm25 and hybrid; default 1.2).")
    command.add_argument("--bm25-b", type=float, help="BM25 b (bm25 and hybrid; default 0.75).")
    command.add_argument("--rrf-k", type=int, help="RRF rank offset (hybrid; default 60).")
    command.add_argument(
        "--candidate-depth",
        type=int,
        help="Results each retriever contributes before fusion (hybrid; default 50).",
    )
    command.add_argument(
        "--reranker",
        choices=[provider.value for provider in RerankerProvider],
        help="Rerank the retrieved candidates (default: no reranking). lexical_coverage is a "
        "deterministic term-matching baseline, not a trained model; http asks the rerank server "
        "set by RAG_RERANKING__HTTP__*.",
    )
    command.add_argument(
        "--rerank-depth",
        type=int,
        help="Candidates taken from the retriever and reranked (needs --reranker; default from "
        "RAG_RERANKING__CANDIDATE_DEPTH, 20).",
    )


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


def _reranking_settings(args: argparse.Namespace) -> RerankingSettings | None:
    """``None`` unless ``--reranker`` was given; other parameters come from RAG_RERANKING__*.

    Raises:
        ValueError: a value is invalid (pydantic's ``ValidationError`` is one), or the ``http``
            reranker has no model name.
    """
    if args.reranker is None:
        return None
    # Not model_dump(): it leaves out the rerank server group.
    values = dict(Settings().reranking)
    values["provider"] = args.reranker
    if args.rerank_depth is not None:
        values["candidate_depth"] = args.rerank_depth
    settings = RerankingSettings.model_validate(values)
    if settings.provider is RerankerProvider.HTTP and settings.http.model is None:
        raise ValueError("--reranker http needs RAG_RERANKING__HTTP__MODEL")
    return settings


def _demo(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        run_demo(args.benchmark, out)
    except (DatasetError, EmptyCorpusError, NotADirectoryError) as exc:
        print(
            f"error: {exc}. Run the demo from the repository folder or pass --benchmark DIR.",
            file=err,
        )
        return EXIT_USAGE
    return EXIT_OK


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
    if args.rerank_depth is not None and args.reranker is None:
        print("error: --rerank-depth needs --reranker", file=err)
        return EXIT_USAGE
    try:
        chunking = _chunking_settings(args)
        retrieval = _retrieval_settings(args)
        reranking = _reranking_settings(args)
        settings = Settings()
    except ValueError as exc:
        print(f"error: invalid settings:\n{exc}", file=err)
        return EXIT_USAGE
    embedding_settings = settings.embeddings
    if settings.storage.backend is not StorageBackend.MEMORY:
        print(
            "note: evaluate always uses the exact in-memory store; RAG_STORAGE__BACKEND is ignored",
            file=err,
        )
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
            reranking=reranking,
        )
    except ExperimentError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_USAGE
    except EmbeddingError as exc:
        print(f"error: embedding failed: {exc}", file=err)
        return EXIT_FAILURES
    except RerankingError as exc:
        print(f"error: reranking failed: {exc}", file=err)
        return EXIT_FAILURES
    finally:
        _close(embedder)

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


def _compare(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        records = load_records(args.results)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read {args.results}: {exc}", file=err)
        return EXIT_USAGE
    if args.baseline is None:
        for number, record in enumerate(records, start=1):
            print(f"{number:>3}  MRR {record.mean['mrr']:.3f}  {record.label()}", file=out)
        return EXIT_OK
    if args.candidate is None:
        print("error: compare needs two row numbers, or none to list the rows", file=err)
        return EXIT_USAGE
    for number in (args.baseline, args.candidate):
        if not 1 <= number <= len(records):
            print(f"error: no row {number}: {args.results} has {len(records)} rows", file=err)
            return EXIT_USAGE
    baseline, candidate = records[args.baseline - 1], records[args.candidate - 1]
    try:
        comparisons = compare_records(baseline, candidate)
    except NotComparableError as exc:
        print(f"error: rows {args.baseline} and {args.candidate}: {exc}", file=err)
        return EXIT_USAGE

    print(f"baseline   row {args.baseline}: {baseline.label()}", file=out)
    print(f"candidate  row {args.candidate}: {candidate.label()}", file=out)
    print(f"rank of the first relevant chunk in the top {max(baseline.k_values)}\n", file=out)
    print(
        f"{'queries':<12}{'count':>6}{'better':>8}{'worse':>7}{'same':>6}{'sign test p':>13}"
        f"{'MRR':>17}",
        file=out,
    )
    for row in summarize(comparisons, args.group):
        print(
            f"{row.name:<12}{row.queries:>6}{row.better:>8}{row.worse:>7}{row.same:>6}"
            f"{row.sign_test_p:>13.3f}{row.baseline_mrr:>8.3f} -> {row.candidate_mrr:.3f}",
            file=out,
        )
    for title, gain in (("better", 1), ("worse", -1)):
        changed = [c for c in comparisons if c.gain == gain]
        if changed:
            print(f"\n{title}", file=out)
            _print_rank_changes(changed, out)
    return EXIT_OK


def _print_rank_changes(changed: Sequence[QueryComparison], out: TextIO) -> None:
    width = max(len(c.query_id) for c in changed)
    for c in changed:
        before, after = (
            "not found" if rank is None else str(rank)
            for rank in (c.baseline_rank, c.candidate_rank)
        )
        print(f"  {c.query_id:<{width}}  {before} -> {after}", file=out)


def _generation_settings(args: argparse.Namespace) -> GenerationSettings:
    values = Settings().generation.model_dump()
    overrides = {"top_k": args.top_k, "context_char_budget": args.context_chars}
    values.update({key: value for key, value in overrides.items() if value is not None})
    return GenerationSettings.model_validate(values)


@dataclass(frozen=True)
class _Answering:
    """What ``ask`` and ``evaluate-answers`` need before they call the chat model."""

    index: CorpusIndex
    chat_model: ChatModel
    generation: GenerationSettings
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    reranking: RerankingSettings | None
    embedder: Embedder | None
    store: VectorStore | None


def _prepare_answering(args: argparse.Namespace, err: TextIO) -> _Answering | int:
    """Settings, clients and index for answering, or the exit code of the problem reported.

    The caller closes the clients of a returned ``_Answering``.
    """
    if args.rerank_depth is not None and args.reranker is None:
        print("error: --rerank-depth needs --reranker", file=err)
        return EXIT_USAGE
    try:
        chunking = _chunking_settings(args)
        retrieval = _retrieval_settings(args)
        reranking = _reranking_settings(args)
        generation = _generation_settings(args)
        settings = Settings()
    except ValueError as exc:
        print(f"error: invalid settings:\n{exc}", file=err)
        return EXIT_USAGE
    corpus: Path = args.corpus
    if not corpus.is_dir():
        print(f"error: {corpus} is not a directory", file=err)
        return EXIT_USAGE
    try:
        chat_model = build_chat_model(generation)
    except ValueError as exc:
        print(f"error: no chat model configured: {exc}", file=err)
        return EXIT_NO_MODEL

    embedder = build_embedder(settings.embeddings) if retrieval.uses_embeddings else None
    store: VectorStore | None = None
    index: CorpusIndex | int | None = None
    try:
        opened = _open_store(settings.storage, embedder, chunking, err)
        if isinstance(opened, int):
            return opened
        store = opened
        index = _load_index(corpus, chunking, retrieval, embedder, reranking, store, err)
    except EmbeddingError as exc:
        return _report_answering_error(exc, err)
    finally:
        if not isinstance(index, CorpusIndex):
            _close(chat_model, embedder, store)
    if not isinstance(index, CorpusIndex):
        return EXIT_USAGE if index is None else index
    return _Answering(
        index, chat_model, generation, chunking, retrieval, reranking, embedder, store
    )


def _report_answering_error(
    error: GenerationError | EmbeddingError | RerankingError, err: TextIO
) -> int:
    """Print a one-line message and return the exit code."""
    if isinstance(error, JudgeUnavailableError):
        print(f"error: the judge model's requests keep failing: {error}", file=err)
        return EXIT_FAILURES
    if isinstance(error, ChatProviderError) and error.status_code is None:
        print(
            f"error: could not reach the chat model server ({error}). Start an "
            "OpenAI-compatible server (for example Ollama) or set RAG_GENERATION__BASE_URL.",
            file=err,
        )
        return EXIT_NO_MODEL
    if isinstance(error, ChatProviderError):
        problem = "chat model request failed"
    elif isinstance(error, GenerationError):
        problem = "generation failed"
    elif isinstance(error, RerankingError):
        problem = "reranking failed"
    else:
        problem = "embedding failed"
    print(f"error: {problem}: {error}", file=err)
    return EXIT_FAILURES


def _ask(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    if not args.question.strip():
        print("error: the question must not be empty", file=err)
        return EXIT_USAGE
    where = dict(args.filters)
    if len(where) < len(args.filters):
        print("error: --filter names the same key twice; a passage cannot match both", file=err)
        return EXIT_USAGE
    ready = _prepare_answering(args, err)
    if isinstance(ready, int):
        return ready
    try:
        answer = generate_answer(
            args.question,
            ready.index.retriever,
            ready.chat_model,
            ready.index.documents,
            ready.generation,
            where=where,
            source_root=args.corpus,
        )
    except (GenerationError, EmbeddingError, RerankingError) as exc:
        return _report_answering_error(exc, err)
    except StorageError as exc:
        return _report_storage_error(exc, args.corpus, err)
    finally:
        _close(ready.chat_model, ready.embedder, ready.store, ready.index.retriever)

    _print_answer(answer, out)
    return EXIT_OK


def _evaluate_answers(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    output: Path | None = args.output
    if output is not None and output.is_dir():
        print(f"error: --output {output} is a directory", file=err)
        return EXIT_USAGE
    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_USAGE
    resume_from: AnswerReport | None = None
    if args.resume is not None:
        resume_from = _load_partial_report(args.resume, err)
        if resume_from is None:
            return EXIT_USAGE
    ready = _prepare_answering(args, err)
    if isinstance(ready, int):
        return ready
    stopped_by: AnswerRunError | AnswerRunInterrupted | None = None
    judge = build_judge_model(ready.generation) if args.judge else None
    try:
        report = evaluate_answers(
            dataset,
            ready.index.retriever,
            ready.chat_model,
            ready.index.documents,
            ready.generation,
            judge=judge,
            source_root=args.corpus,
            run=_describe_answer_run(args, ready, dataset),
            resume_from=resume_from,
        )
    except ResumeMismatchError as exc:
        print(f"error: --resume {args.resume}: {exc}", file=err)
        return EXIT_USAGE
    except AnswerRunStoppedError as exc:
        report, stopped_by = exc.report, exc.error
    except AnswerRunInterrupted as exc:
        report = exc.report
        stopped_by = exc
    except (GenerationError, EmbeddingError, RerankingError, StorageError) as exc:
        return _report_run_error(exc, args.corpus, err)
    finally:
        _close(ready.chat_model, judge, ready.embedder, ready.store, ready.index.retriever)

    _print_answer_report(report, out)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {output}", file=out)
    if isinstance(stopped_by, AnswerRunInterrupted):
        print("error: interrupted", file=err)
        return EXIT_INTERRUPTED
    if stopped_by is not None:
        _report_run_error(stopped_by, args.corpus, err)
        return EXIT_FAILURES
    return EXIT_FAILURES if report.overall.failed or report.overall.unjudged else EXIT_OK


def _load_partial_report(path: Path, err: TextIO) -> AnswerReport | None:
    try:
        return AnswerReport.model_validate_json(path.read_bytes())
    except OSError as exc:
        print(f"error: --resume {path}: {exc.strerror or exc}", file=err)
    except ValidationError as exc:
        print(
            f"error: --resume {path} is not an evaluate-answers report "
            f"({exc.error_count()} validation errors)",
            file=err,
        )
    return None


def _report_run_error(
    error: GenerationError | EmbeddingError | RerankingError | StorageError,
    corpus: Path,
    err: TextIO,
) -> int:
    if isinstance(error, StorageError):
        return _report_storage_error(error, corpus, err)
    return _report_answering_error(error, err)


def _describe_answer_run(
    args: argparse.Namespace, ready: _Answering, dataset: Sequence[EvalQuery]
) -> AnswerRun:
    embedder = ready.embedder
    return AnswerRun(
        recorded_at=datetime.now(UTC).replace(microsecond=0),
        rag_system_version=__version__,
        corpus=CorpusFingerprint.of(args.corpus, list(ready.index.documents.values())),
        dataset=DatasetFingerprint.of(args.dataset, dataset),
        chunking=ready.chunking,
        retrieval=ready.retrieval,
        reranking=ready.reranking,
        embedding=EmbeddingDescription.of(embedder) if embedder is not None else None,
        chunks=ready.index.chunk_count,
    )


def _print_answer_report(report: AnswerReport, out: TextIO) -> None:
    print(report.summary(), file=out)
    for query in report.queries:
        if query.outcome == "failed":
            print(f"  FAILED {query.query_id}: {query.error}", file=out)
        elif query.judgement is not None and query.judgement.error is not None:
            print(f"  UNJUDGED {query.query_id}: {query.judgement.error}", file=out)


def _load_index(
    corpus: Path,
    chunking: ChunkingSettings,
    retrieval: RetrievalSettings,
    embedder: Embedder | None,
    reranking: RerankingSettings | None,
    store: VectorStore | None,
    err: TextIO,
) -> CorpusIndex | int | None:
    """Index ``corpus``, reporting skipped files.

    ``None`` (already reported) if no file loaded; an exit code (already reported) if ``store``
    is out of date with the corpus.
    """
    index: CorpusIndex | None
    try:
        index = build_corpus_index(
            corpus,
            chunking=chunking,
            retrieval=retrieval,
            embedder=embedder,
            reranking=reranking,
            store=store,
        )
        failures = index.failures
    except EmptyCorpusError as exc:
        index, failures = None, exc.failures
    except CollectionOutOfDateError as exc:
        return _report_storage_error(exc, corpus, err)
    for failure in failures:
        print(f"warning: skipped {failure.path}: {failure.error_type}", file=err)
    if index is None:
        print(f"error: {corpus} contains no loadable documents", file=err)
    return index


def _open_store(
    storage: StorageSettings,
    embedder: Embedder | None,
    chunking: ChunkingSettings,
    err: TextIO,
) -> VectorStore | int | None:
    """The pgvector collection for dense retrieval, ``None`` when the corpus is embedded in
    memory (memory backend, or BM25 without an embedder), or the exit code of the problem
    reported."""
    if storage.backend is StorageBackend.MEMORY or embedder is None:
        return None
    try:
        return build_store(storage, embedder, chunking=chunking)
    except StorageError as exc:
        return _report_storage_error(exc, None, err)


def _report_storage_error(error: StorageError, corpus: Path | None, err: TextIO) -> int:
    """Print a one-line message with what to do about it and return the exit code."""
    if isinstance(error, StorageUnavailableError):
        print(
            f"error: could not reach the vector database ({error}). Start it (docker compose "
            "up -d --wait) or check RAG_STORAGE__DATABASE_URL.",
            file=err,
        )
    elif isinstance(error, EmbeddingMismatchError | ChunkingMismatchError):
        print(
            f"error: {error}. Use the settings the collection was built with, or another "
            "RAG_STORAGE__COLLECTION.",
            file=err,
        )
    elif isinstance(error, CollectionOutOfDateError):
        print(
            f"error: {error}. Run: python -m rag_system index {corpus} (with the same chunking "
            "and embedding settings).",
            file=err,
        )
    else:
        print(f"error: {error}", file=err)
    return EXIT_NO_STORE


def _index(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        chunking = _chunking_settings(args)
        settings = Settings()
    except ValidationError as exc:
        print(f"error: invalid settings:\n{exc}", file=err)
        return EXIT_USAGE
    if settings.storage.backend is StorageBackend.MEMORY:
        print(
            "error: index fills a persistent collection; set RAG_STORAGE__BACKEND=pgvector and "
            "RAG_STORAGE__DATABASE_URL (the memory backend keeps nothing between runs)",
            file=err,
        )
        return EXIT_USAGE
    corpus: Path = args.corpus
    if not corpus.is_dir():
        print(f"error: {corpus} is not a directory", file=err)
        return EXIT_USAGE

    embedder = build_embedder(settings.embeddings)
    store: VectorStore | None = None
    try:
        opened = _open_store(settings.storage, embedder, chunking, err)
        if isinstance(opened, int):
            return opened
        assert opened is not None  # pgvector backend with an embedder
        store = opened
        report = index_corpus(corpus, chunking=chunking, embedder=embedder, store=store)
    except EmptyCorpusError as exc:
        for failure in exc.failures:
            print(f"warning: skipped {failure.path}: {failure.error_type}", file=err)
        print(f"error: {corpus} contains no loadable documents", file=err)
        return EXIT_USAGE
    except EmbeddingError as exc:
        print(f"error: embedding failed: {exc} (chunks stored so far are kept)", file=err)
        return EXIT_FAILURES
    except StorageError as exc:
        return _report_storage_error(exc, corpus, err)
    finally:
        _close(embedder, store)
    _print_index_report(
        report, settings.storage.collection, embedder.model_name, chunking, out, err
    )
    return EXIT_OK


def _collections(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    try:
        settings = Settings()
    except ValidationError as exc:
        print(f"error: invalid settings:\n{exc}", file=err)
        return EXIT_USAGE
    if args.yes and args.drop is None:
        print("error: --yes confirms --drop NAME; nothing to confirm", file=err)
        return EXIT_USAGE
    storage = settings.storage
    if storage.backend is StorageBackend.MEMORY:
        print(
            "error: collections live in pgvector; set RAG_STORAGE__BACKEND=pgvector and "
            "RAG_STORAGE__DATABASE_URL (the memory backend keeps nothing between runs)",
            file=err,
        )
        return EXIT_USAGE
    if args.drop is not None:
        try:
            check_collection_name(args.drop)
        except ValueError as exc:
            print(f"error: {exc}", file=err)
            return EXIT_USAGE
    assert storage.database_url is not None  # enforced by StorageSettings
    conninfo = storage.database_url.get_secret_value()
    try:
        # Imported here: psycopg is an optional extra.
        from rag_system.storage.pgvector import drop_collection, list_collections
    except ImportError:
        print(
            "error: the pgvector backend needs psycopg; install the 'pgvector' extra "
            "(pip install -e '.[pgvector]')",
            file=err,
        )
        return EXIT_USAGE
    try:
        found = list_collections(conninfo)
        if args.drop is None:
            _print_collections(found, storage.collection, out)
            return EXIT_OK
        target = next((info for info in found if info.name == args.drop), None)
        if not args.yes:
            if target is None:
                print(f"error: there is no collection {args.drop!r}", file=err)
                return EXIT_USAGE
            print(
                f"would drop collection {target.name} ({_chunk_count(target.chunks)}, "
                f"{target.model_name}); run again with --yes to drop it",
                file=err,
            )
            return EXIT_USAGE
        dropped = drop_collection(conninfo, args.drop)
    except StorageError as exc:
        return _report_storage_error(exc, None, err)
    if dropped is None:
        print(f"error: there is no collection {args.drop!r}", file=err)
        return EXIT_USAGE
    print(f"dropped collection {args.drop} ({_chunk_count(dropped)})", file=out)
    return EXIT_OK


def _print_collections(found: Sequence["CollectionInfo"], selected: str, out: TextIO) -> None:
    if not found:
        print("no collections (python -m rag_system index CORPUS creates one)", file=out)
        return
    rows = [
        (
            f"{'*' if info.name == selected else ' '} {info.name}",
            "no table" if info.chunks is None else str(info.chunks),
            f"{info.model_name} ({info.dimensions} dims)",
            _describe_chunking(info.chunking),
        )
        for info in found
    ]
    header = ("  collection", "chunks", "embedding model", "chunking")
    widths = [max(len(row[column]) for row in (header, *rows)) for column in range(3)]
    for name, chunks, model, chunking in (header, *rows):
        line = f"{name:<{widths[0]}}  {chunks:>{widths[1]}}  {model:<{widths[2]}}  {chunking}"
        print(line.rstrip(), file=out)


def _chunk_count(chunks: int | None) -> str:
    return "no table" if chunks is None else f"{chunks} chunk{'' if chunks == 1 else 's'}"


def _describe_chunking(signature: str | None) -> str:
    """``strategy size/overlap`` from a recorded chunking signature, else the text as stored."""
    if signature is None:
        return "not recorded"
    try:
        chunking = ChunkingSettings.model_validate_json(signature)
    except ValidationError:
        return signature
    return f"{chunking.strategy.value} {chunking.chunk_size}/{chunking.chunk_overlap}"


def _print_index_report(
    report: IndexReport,
    collection: str,
    model_name: str,
    chunking: ChunkingSettings,
    out: TextIO,
    err: TextIO,
) -> None:
    for failure in report.failures:
        print(f"warning: skipped {failure.path}: {failure.error_type}", file=err)
    print(
        f"collection {collection}: {model_name}, {chunking.strategy.value} "
        f"{chunking.chunk_size}/{chunking.chunk_overlap}; {report.documents} documents, "
        f"{report.chunks} chunks",
        file=out,
    )
    print(
        f"added {report.added}, already stored {report.skipped}, removed {report.removed}",
        file=out,
    )


def _close(*clients: object) -> None:
    """Close the clients that hold a connection pool (the protocols do not require one)."""
    for client in clients:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def _serve(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    if args.rerank_depth is not None and args.reranker is None:
        print("error: --rerank-depth needs --reranker", file=err)
        return EXIT_USAGE
    if not 0 < args.port < 65536:
        print("error: --port must be between 1 and 65535", file=err)
        return EXIT_USAGE
    try:
        chunking = _chunking_settings(args)
        retrieval = _retrieval_settings(args)
        reranking = _reranking_settings(args)
        settings = Settings()
    except ValueError as exc:
        print(f"error: invalid settings:\n{exc}", file=err)
        return EXIT_USAGE
    corpus: Path = args.corpus
    if not corpus.is_dir():
        print(f"error: {corpus} is not a directory", file=err)
        return EXIT_USAGE

    generation = settings.generation
    embedder = build_embedder(settings.embeddings) if retrieval.uses_embeddings else None
    chat_model = build_chat_model(generation) if generation.model is not None else None
    store: VectorStore | None = None
    retriever: Retriever | None = None
    try:
        opened = _open_store(settings.storage, embedder, chunking, err)
        if isinstance(opened, int):
            return opened
        store = opened
        index = _load_index(corpus, chunking, retrieval, embedder, reranking, store, err)
        if not isinstance(index, CorpusIndex):
            return EXIT_USAGE if index is None else index
        retriever = index.retriever
        if chat_model is None:
            print("warning: RAG_GENERATION__MODEL is not set; /ask will answer 503", file=err)
        stored = f", vectors from collection {settings.storage.collection}" if store else ""
        print(
            f"indexed {corpus}: {len(index.documents)} documents, {index.chunk_count} chunks, "
            f"{index.retriever.name}{stored}; serving on http://{args.host}:{args.port}",
            file=out,
            flush=True,
        )
        configure_json_logging(err)
        app = create_app(index, chat_model=chat_model, generation=generation, api=settings.api)
        # The app logs every request itself; uvicorn's own messages use the JSON handler too.
        uvicorn.run(app, host=args.host, port=args.port, log_config=None, access_log=False)
    except EmbeddingError as exc:
        print(f"error: embedding failed: {exc}", file=err)
        return EXIT_FAILURES
    finally:
        _close(chat_model, embedder, store, retriever)
    return EXIT_OK


def _print_answer(answer: Answer, out: TextIO) -> None:
    print(answer.text, file=out)
    print("", file=out)
    print(f"model: {answer.model}  retriever: {answer.retriever}", file=out)
    if answer.citations:
        print("citations:", file=out)
        for citation in answer.citations:
            where = f"{citation.label}  {citation.pages}" if citation.pages else citation.label
            print(
                f"  [{citation.number}] {where}  chars {citation.start}-{citation.end}  "
                f"chunk {citation.chunk_id[:12]}",
                file=out,
            )
    if answer.invalid_markers:
        numbers = ", ".join(f"[{number}]" for number in answer.invalid_markers)
        print(
            f"warning: the answer cites {numbers}, which match no passage "
            f"(passages are [1]-[{len(answer.context)}])",
            file=out,
        )
    if answer.uncited:
        print("warning: the answer has no citations; treat it as unsupported", file=out)
    if not answer.model_called:
        print("note: no passage fitted the context, so the model was not asked", file=out)
    print(
        f"context: {len(answer.context)} passage(s) used, {len(answer.dropped)} dropped "
        "over the character budget",
        file=out,
    )


def main(
    argv: Sequence[str] | None = None, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    args = _parser().parse_args(argv)
    out, err = out or sys.stdout, err or sys.stderr
    for stream in (out, err):
        # Answers, file names and titles can hold characters a Windows console or pipe encoding
        # lacks; print an escape sequence instead of failing after the work is done.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    try:
        return _dispatch(args, out, err)
    except KeyboardInterrupt:
        print("error: interrupted", file=err)
        return EXIT_INTERRUPTED


def _dispatch(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    if args.command == "demo":
        return _demo(args, out, err)
    if args.command == "ingest":
        return _ingest(args, out, err)
    if args.command == "evaluate":
        return _evaluate(args, out, err)
    if args.command == "compare":
        return _compare(args, out, err)
    if args.command == "ask":
        return _ask(args, out, err)
    if args.command == "evaluate-answers":
        return _evaluate_answers(args, out, err)
    if args.command == "serve":
        return _serve(args, out, err)
    if args.command == "index":
        return _index(args, out, err)
    if args.command == "collections":
        return _collections(args, out, err)
    raise AssertionError(f"unhandled command {args.command!r}")
