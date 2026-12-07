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
  wired into the CLI yet.
- **Vector storage** (`rag_system.storage`): a `VectorStore` protocol (upsert by chunk id,
  `search(query_vector, k, where)` with exact-match metadata filters and a `document_id`
  filter) and `InMemoryVectorStore`, exact brute-force cosine search. A store is bound to one
  embedding model and dimension and refuses vectors from another. It is meant for tests, small
  corpora and as the exact reference for evaluation; pgvector is the planned persistent store.
- **Baseline retrieval** (`rag_system.retrieval`): a `Retriever` protocol and
  `DenseRetriever(embedder, store)`, which indexes chunks and returns the nearest ones for a
  query. Keyword and hybrid retrievers will implement the same protocol.
- **Retrieval evaluation** (`rag_system.evaluation`): Recall@k, Precision@k, MRR and graded
  nDCG@k, plus a JSONL dataset format and `evaluate_retrieval(retriever, dataset)`, which
  returns per-query metrics (with found and missed evidence) and means. Queries are judged by
  short evidence passages a relevant chunk must contain, not by chunk ids, so one dataset
  stays valid across machines and chunking settings. See
  `docs/adr/0003-retrieval-evaluation.md`.
- **CLI**: `python -m rag_system ingest <path>` prints document and chunk counts and
  any failures.

## Planned (not implemented yet)

pgvector storage (Docker), document-level metadata filters, BM25 keyword retrieval and hybrid
fusion, reranking, a committed evaluation dataset with recorded experiment results, answer
evaluation (groundedness, relevance), LLM generation with citations, a FastAPI API,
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

## Evaluating retrieval

```python
from pathlib import Path

from rag_system.chunking import RecursiveChunker
from rag_system.embeddings import HashingEmbedder
from rag_system.evaluation import evaluate_retrieval, load_dataset
from rag_system.ingestion import ingest_directory
from rag_system.retrieval import DenseRetriever
from rag_system.storage import InMemoryVectorStore

documents = ingest_directory(Path("tests/fixtures")).documents
chunker = RecursiveChunker(chunk_size=200, chunk_overlap=0)
embedder = HashingEmbedder(dimensions=512)
retriever = DenseRetriever(
    embedder, InMemoryVectorStore(model_name=embedder.model_name, dimensions=512)
)
retriever.index([chunk for document in documents for chunk in chunker.chunk(document)])

report = evaluate_retrieval(retriever, load_dataset(Path("eval.jsonl")), k_values=(1, 3, 5))
print(report.summary())
```

`eval.jsonl` holds one query per line:

```json
{"id": "q1", "query": "install python homebrew macos", "passages": [{"text": "Install Python with Homebrew", "grade": 2}]}
```

## Layout

```
src/rag_system/
  config.py        settings
  models.py        Document, Chunk
  ingestion/       loaders, registry, normalization, file and directory ingest
  chunking/        Chunker protocol, strategies, factory
  embeddings/      Embedder protocol, hashing and OpenAI-compatible providers, factory
  storage/         VectorStore protocol, exact in-memory store
  retrieval/       Retriever protocol, dense baseline retriever
  evaluation/      metrics, JSONL datasets, retrieval evaluation report
  cli.py           argparse CLI
tests/             pytest suite and fixtures
docs/adr/          architecture decision records
```

See `docs/adr/0001-architecture-and-module-boundaries.md` for the module boundaries and
`docs/adr/0002-embedding-providers.md` for the embedding design and
`docs/adr/0003-retrieval-evaluation.md` for storage, retrieval and evaluation.
