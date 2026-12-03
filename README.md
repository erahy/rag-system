# rag-system

A modular retrieval-augmented generation (RAG) system, built step by step.

## What exists today

- **Configuration** (`rag_system.config`): typed settings loaded from the environment
  (`RAG_` prefix) or a `.env` file, validated on load.
- **Domain models** (`rag_system.models`): `Document` and `Chunk` with deterministic ids.
  Every chunk stores exact character offsets into its document's normalized text
  (`document.text[chunk.start:chunk.end] == chunk.text`), which later stages will use
  for citations.
- **Ingestion** (`rag_system.ingestion`): loaders for `.txt`, `.md`/`.markdown`,
  `.html`/`.htm` and `.pdf`, chosen by file extension through a small registry, plus
  pure text-normalization functions. Ingesting a directory collects per-file failures
  (unsupported types, unreadable or non-UTF-8 files, broken PDFs, files with no text)
  instead of stopping at the first bad file. Hidden files and directories (`.git`,
  `.venv`, ...) are skipped. Text files must be UTF-8; PDFs need a text layer (no OCR).
- **Chunking** (`rag_system.chunking`): three strategies behind one `Chunker` protocol:
  - `fixed`: fixed-size character windows with overlap.
  - `recursive`: splits on paragraphs, then lines, sentences and words so that no chunk
    exceeds the size limit, then packs neighbouring pieces with overlap.
  - `markdown`: splits on ATX headings (`#` to `######`, ignoring fenced code) and
    stores the heading path (for example `Install > Linux`) in chunk metadata; long
    sections are split recursively.
- **CLI**: `python -m rag_system ingest <path>` prints document and chunk counts and
  any failures.

## Planned (not implemented yet)

Embedding providers behind an interchangeable interface, pgvector storage, metadata
filtering, hybrid semantic and keyword retrieval, reranking, evaluation (Recall@K,
Precision@K, MRR, NDCG, groundedness), LLM generation with citations, a FastAPI API,
observability and Docker packaging.

## Setup

Requires Python 3.12 or newer.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

On Linux or macOS use `.venv/bin/python` instead of `.venv\Scripts\python`.

Copy `.env.example` to `.env` to change the defaults.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_CHUNKING__STRATEGY` | `recursive` | `fixed`, `recursive` or `markdown` |
| `RAG_CHUNKING__CHUNK_SIZE` | `1000` | Maximum chunk length in characters (> 0) |
| `RAG_CHUNKING__CHUNK_OVERLAP` | `150` | Overlap in characters (>= 0 and < chunk size) |

## Commands

```powershell
# Ingest a file or directory and show counts (exit code 1 if any file failed)
.venv\Scripts\python -m rag_system ingest tests\fixtures
.venv\Scripts\python -m rag_system ingest docs --strategy markdown --chunk-size 500 --chunk-overlap 50

# Quality checks
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m mypy src
.venv\Scripts\python -m pytest

# Regenerate the PDF test fixture (tests/fixtures/sample.pdf) after changing its builder
.venv\Scripts\python -m tests.pdf_builder
```

## Layout

```
src/rag_system/
  config.py        settings
  models.py        Document, Chunk
  ingestion/       loaders, registry, normalization, file and directory ingest
  chunking/        Chunker protocol, strategies, factory
  cli.py           argparse CLI
tests/             pytest suite and fixtures
docs/adr/          architecture decision records
```

See `docs/adr/0001-architecture-and-module-boundaries.md` for the module boundaries.
