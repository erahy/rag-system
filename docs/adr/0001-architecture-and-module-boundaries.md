# ADR 0001: Architecture and module boundaries

- Status: accepted
- Date: 2026-12-03

## Context

The system will grow into a full RAG pipeline: ingestion, chunking, embeddings, vector
storage, hybrid retrieval, reranking, evaluation, generation with citations, an HTTP API
and observability. Each stage needs to be swappable (embedding vendor, reranker, LLM)
and testable on its own, without building abstractions before a second implementation
exists.

## Decision

### Module layout

One Python package, `rag_system`, with one subpackage per pipeline stage. Stages talk
to each other only through the domain models in `rag_system.models`.

| Module | Responsibility | Status |
| --- | --- | --- |
| `config` | Typed settings from env / `.env` (`RAG_` prefix, `__` for nesting) | done |
| `models` | `Document`, `Chunk`, metadata types, deterministic ids | done |
| `ingestion` | File loaders (registry by extension), normalization, directory ingest | done |
| `chunking` | `Chunker` protocol, fixed / recursive / markdown strategies, factory | done |
| `embeddings` | Provider protocol plus concrete providers (ADR 0002) | done |
| `storage` | pgvector persistence of documents, chunks and vectors | planned |
| `retrieval` | Semantic, keyword and hybrid search with metadata filters | planned |
| `reranking` | Configurable rerankers | planned |
| `evaluation` | Recall@K, Precision@K, MRR, NDCG, groundedness | planned |
| `generation` | LLM providers, prompting, citations | planned |
| `api` | FastAPI application and orchestration | planned |

Rules:

- `ingestion` and `chunking` depend on `models` (and `config` only in the chunking
  factory); they never import each other. Later stages follow the same rule:
  `retrieval` does not import `generation`, and so on. Wiring stages together is the job
  of an orchestration layer (today the CLI, later the API).
- Interfaces are `typing.Protocol`s, introduced only where more than one implementation
  exists or is immediately planned (loaders, chunkers). Vendor SDKs stay behind those
  protocols so no stage is tied to one vendor.
- Failures are typed: `IngestionError` subclasses carry the failing path. Batch
  operations collect per-item failures and return them instead of aborting.

### Why a `src` layout

Tests run against the installed package (`pip install -e .`), not against whatever
happens to be importable from the repository root. This catches missing package files
and packaging mistakes early, and keeps test helpers out of the importable package.

### Why chunks carry character offsets

Each `Chunk` stores `start` and `end` into its document's normalized text, and the model
validates `end - start == len(text)`. Citations can then point to an exact span in
the source document, and highlighting or context expansion (neighbouring text) needs
no fuzzy matching.

To keep offsets meaningful, normalization happens once in ingestion, and
`Document.text` is the normalized text. Chunkers never change text; they only choose
spans (trimming whitespace at the edges). Document ids hash the source plus the
normalized text, and chunk ids hash the document id plus the span, so re-ingesting
unchanged content gives the same ids. A change to the normalization rules changes ids,
which is intended because the offsets change too.

### Why pgvector is planned for storage

PostgreSQL with pgvector keeps vectors, chunk text, metadata and keyword search
(PostgreSQL full-text search) in one transactional store. Metadata filtering is plain
SQL, hybrid retrieval can be done in one database, and operations stay simple (one
service, standard backups). A dedicated vector database can be added behind the storage
interface later if scale requires it.

## Consequences

- Adding a file format means writing one loader and registering its extension.
- Adding a chunking strategy means one class plus one factory entry.
- Offsets are only valid against `Document.text`; anything that changes that text must
  produce a new `Document` (and new ids).
- Character offsets are not page numbers. PDF page boundaries are not yet mapped onto
  offsets; only `page_count` is stored today.
