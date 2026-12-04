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
- **Embeddings** (`rag_system.embeddings`): an `Embedder` protocol (`embed_documents`,
  `embed_query`, `dimensions`, `model_name`) with two providers, selected by
  `build_embedder(settings.embeddings)`:
  - `hashing` (default): deterministic feature hashing into an L2-normalized vector.
    Identical across processes and machines, needs no network. It is a baseline and test
    embedder, not a semantic model.
  - `openai_compatible`: HTTP client for `POST {base_url}/embeddings`, the request shape
    used by OpenAI and by local servers such as Ollama, vLLM and LM Studio. Batches
    requests, keeps input order, validates the response (count, indices, dimensions,
    finite numbers) and retries 429, 5xx and network errors with capped exponential
    backoff. Its tests use a mocked transport; it has not been run against a live
    service in this repository.

  `embed_chunks(embedder, chunks)` returns `(chunk_id, vector)` pairs. Embedding is not
  wired into the CLI yet, and vectors are not stored anywhere.
- **CLI**: `python -m rag_system ingest <path>` prints document and chunk counts and
  any failures.

## Planned (not implemented yet)

Further embedding providers, pgvector storage, metadata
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
| `RAG_EMBEDDINGS__PROVIDER` | `hashing` | `hashing` or `openai_compatible` |
| `RAG_EMBEDDINGS__MODEL` | unset | Model name; required for `openai_compatible` |
| `RAG_EMBEDDINGS__DIMENSIONS` | `256` | Vector length; must match the model's output |
| `RAG_EMBEDDINGS__BASE_URL` | `https://api.openai.com/v1` | API base URL (`/embeddings` is appended) |
| `RAG_EMBEDDINGS__API_KEY` | unset | Bearer token; leave unset for local servers |
| `RAG_EMBEDDINGS__BATCH_SIZE` | `64` | Texts per request (1 to 2048) |
| `RAG_EMBEDDINGS__TIMEOUT` | `30` | Request timeout in seconds |
| `RAG_EMBEDDINGS__MAX_RETRIES` | `3` | Retries on 429, 5xx and network errors (0 to 10) |

For example, a local Ollama server with `nomic-embed-text` would use
`RAG_EMBEDDINGS__PROVIDER=openai_compatible`, `RAG_EMBEDDINGS__MODEL=nomic-embed-text`,
`RAG_EMBEDDINGS__DIMENSIONS=768` and `RAG_EMBEDDINGS__BASE_URL=http://localhost:11434/v1`.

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
  embeddings/      Embedder protocol, hashing and OpenAI-compatible providers, factory
  cli.py           argparse CLI
tests/             pytest suite and fixtures
docs/adr/          architecture decision records
```

See `docs/adr/0001-architecture-and-module-boundaries.md` for the module boundaries and
`docs/adr/0002-embedding-providers.md` for the embedding design.
