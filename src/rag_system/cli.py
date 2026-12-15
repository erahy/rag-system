"""Command-line entry point.

- ``python -m rag_system ingest <path>``: load and chunk files, print counts and failures.
- ``python -m rag_system evaluate <corpus> <dataset>``: run one retrieval experiment (dense, BM25
  or hybrid, optionally reranked), print its metrics and optionally append the record to a
  results file.
- ``python -m rag_system ask <corpus> "<question>"``: retrieve (and optionally rerank) passages
  from a corpus, ask the configured chat model (``RAG_GENERATION__*``) and print the answer with
  numbered citations.
- ``python -m rag_system serve <corpus>``: index a corpus once and serve ``/health``, ``/search``
  and ``/ask`` over HTTP until interrupted, logging JSON lines to stderr.
"""

import argparse
import io
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

import uvicorn
from pydantic import ValidationError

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
)
from rag_system.corpus_index import CorpusIndex, EmptyCorpusError, build_corpus_index
from rag_system.embeddings import Embedder, build_embedder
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
from rag_system.generation import (
    Answer,
    ChatProviderError,
    GenerationError,
    build_chat_model,
    generate_answer,
)
from rag_system.ingestion import ingest_path
from rag_system.observability import configure_json_logging

EXIT_OK = 0
EXIT_FAILURES = 1
EXIT_USAGE = 2
EXIT_NO_MODEL = 2
"""``ask``: no chat model is configured, or its server could not be reached."""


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
    _add_chunking_options(ask)
    _add_retrieval_options(ask, default=RetrievalMethod.BM25)
    ask.add_argument(
        "--top-k", type=int, help="Passages to retrieve (default from RAG_GENERATION__TOP_K)."
    )
    ask.add_argument(
        "--context-chars",
        type=int,
        help="Context budget in characters (default from RAG_GENERATION__CONTEXT_CHAR_BUDGET).",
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
    return parser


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
        "deterministic term-matching baseline, not a trained model.",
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
    """``None`` unless ``--reranker`` was given; other parameters come from RAG_RERANKING__*."""
    if args.reranker is None:
        return None
    values = Settings().reranking.model_dump()
    values["provider"] = args.reranker
    if args.rerank_depth is not None:
        values["candidate_depth"] = args.rerank_depth
    return RerankingSettings.model_validate(values)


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
            reranking=reranking,
        )
    except ExperimentError as exc:
        print(f"error: {exc}", file=err)
        return EXIT_USAGE
    except EmbeddingError as exc:
        print(f"error: embedding failed: {exc}", file=err)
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


def _generation_settings(args: argparse.Namespace) -> GenerationSettings:
    values = Settings().generation.model_dump()
    overrides = {"top_k": args.top_k, "context_char_budget": args.context_chars}
    values.update({key: value for key, value in overrides.items() if value is not None})
    return GenerationSettings.model_validate(values)


def _ask(args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    if not args.question.strip():
        print("error: the question must not be empty", file=err)
        return EXIT_USAGE
    if args.rerank_depth is not None and args.reranker is None:
        print("error: --rerank-depth needs --reranker", file=err)
        return EXIT_USAGE
    try:
        chunking = _chunking_settings(args)
        retrieval = _retrieval_settings(args)
        reranking = _reranking_settings(args)
        generation = _generation_settings(args)
        embedding_settings = Settings().embeddings
    except ValidationError as exc:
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

    embedder = build_embedder(embedding_settings) if retrieval.uses_embeddings else None
    try:
        index = _load_index(corpus, chunking, retrieval, embedder, reranking, err)
        if index is None:
            return EXIT_USAGE
        answer = generate_answer(
            args.question,
            index.retriever,
            chat_model,
            index.documents,
            generation,
            source_root=corpus,
        )
    except ChatProviderError as exc:
        if exc.status_code is None:
            print(
                f"error: could not reach the chat model server ({exc}). Start an "
                "OpenAI-compatible server (for example Ollama) or set RAG_GENERATION__BASE_URL.",
                file=err,
            )
            return EXIT_NO_MODEL
        print(f"error: chat model request failed: {exc}", file=err)
        return EXIT_FAILURES
    except GenerationError as exc:
        print(f"error: generation failed: {exc}", file=err)
        return EXIT_FAILURES
    except EmbeddingError as exc:
        print(f"error: embedding failed: {exc}", file=err)
        return EXIT_FAILURES
    finally:
        _close(chat_model, embedder)

    _print_answer(answer, out)
    return EXIT_OK


def _load_index(
    corpus: Path,
    chunking: ChunkingSettings,
    retrieval: RetrievalSettings,
    embedder: Embedder | None,
    reranking: RerankingSettings | None,
    err: TextIO,
) -> CorpusIndex | None:
    """Index ``corpus``, reporting skipped files; ``None`` (already reported) if none loaded."""
    index: CorpusIndex | None
    try:
        index = build_corpus_index(
            corpus,
            chunking=chunking,
            retrieval=retrieval,
            embedder=embedder,
            reranking=reranking,
        )
        failures = index.failures
    except EmptyCorpusError as exc:
        index, failures = None, exc.failures
    for failure in failures:
        print(f"warning: skipped {failure.path}: {failure.error_type}", file=err)
    if index is None:
        print(f"error: {corpus} contains no loadable documents", file=err)
    return index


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
    except ValidationError as exc:
        print(f"error: invalid settings:\n{exc}", file=err)
        return EXIT_USAGE
    corpus: Path = args.corpus
    if not corpus.is_dir():
        print(f"error: {corpus} is not a directory", file=err)
        return EXIT_USAGE

    generation = settings.generation
    embedder = build_embedder(settings.embeddings) if retrieval.uses_embeddings else None
    chat_model = build_chat_model(generation) if generation.model is not None else None
    try:
        index = _load_index(corpus, chunking, retrieval, embedder, reranking, err)
        if index is None:
            return EXIT_USAGE
        if chat_model is None:
            print("warning: RAG_GENERATION__MODEL is not set; /ask will answer 503", file=err)
        print(
            f"indexed {corpus}: {len(index.documents)} documents, {index.chunk_count} chunks, "
            f"{index.retriever.name}; serving on http://{args.host}:{args.port}",
            file=out,
            flush=True,
        )
        configure_json_logging(err)
        app = create_app(index, chat_model=chat_model, generation=generation)
        # The app logs every request itself; uvicorn's own messages use the JSON handler too.
        uvicorn.run(app, host=args.host, port=args.port, log_config=None, access_log=False)
    except EmbeddingError as exc:
        print(f"error: embedding failed: {exc}", file=err)
        return EXIT_FAILURES
    finally:
        _close(chat_model, embedder)
    return EXIT_OK


def _print_answer(answer: Answer, out: TextIO) -> None:
    print(answer.text, file=out)
    print("", file=out)
    print(f"model: {answer.model}  retriever: {answer.retriever}", file=out)
    if answer.citations:
        print("citations:", file=out)
        for citation in answer.citations:
            print(
                f"  [{citation.number}] {citation.label}  chars {citation.start}-{citation.end}  "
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
    if args.command == "ingest":
        return _ingest(args, out, err)
    if args.command == "evaluate":
        return _evaluate(args, out, err)
    if args.command == "ask":
        return _ask(args, out, err)
    if args.command == "serve":
        return _serve(args, out, err)
    raise AssertionError(f"unhandled command {args.command!r}")
