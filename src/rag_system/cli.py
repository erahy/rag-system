"""Command-line entry point: ``python -m rag_system ingest <path>``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from rag_system.chunking import build_chunker
from rag_system.config import ChunkingSettings, ChunkingStrategy, Settings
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
    ingest.add_argument(
        "--strategy",
        choices=[strategy.value for strategy in ChunkingStrategy],
        help="Chunking strategy (default from RAG_CHUNKING__STRATEGY).",
    )
    ingest.add_argument("--chunk-size", type=int, help="Maximum chunk length in characters.")
    ingest.add_argument("--chunk-overlap", type=int, help="Overlap between chunks in characters.")
    return parser


def _chunking_settings(args: argparse.Namespace) -> ChunkingSettings:
    values = Settings().chunking.model_dump()
    overrides = {
        "strategy": args.strategy,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }
    values.update({key: value for key, value in overrides.items() if value is not None})
    return ChunkingSettings.model_validate(values)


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


def main(
    argv: Sequence[str] | None = None, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    args = _parser().parse_args(argv)
    if args.command == "ingest":
        return _ingest(args, out or sys.stdout, err or sys.stderr)
    raise AssertionError(f"unhandled command {args.command!r}")
