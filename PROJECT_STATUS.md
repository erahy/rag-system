# Project Status: rag-system

Last updated: 2026-12-03 (session 1)

## Objective

A modular, production-oriented Retrieval-Augmented Generation system covering the whole
lifecycle: multi-format ingestion, cleaning and configurable chunking, interchangeable
embedding providers, pgvector storage, metadata filtering, hybrid retrieval, configurable
reranking, retrieval and answer-quality evaluation with reproducible experiments, cited LLM
generation, an API, observability and Docker-based local development. Improvements (hybrid,
reranking) must be measured against baselines, not assumed.

## Current architecture

```
src/rag_system/
  config.py        Settings (RAG_ env prefix, nested with __), ChunkingSettings
  models.py        Document, Chunk (deterministic ids, exact char offsets, self-validating)
  cli.py           python -m rag_system ingest <path> [--strategy --chunk-size --chunk-overlap]
  ingestion/       LoaderRegistry (.txt .md .markdown .html .htm .pdf), loaders, normalize,
                   pipeline (directory ingest returns documents + per-file failures), typed errors
  chunking/        Chunker protocol, fixed / recursive / markdown strategies, build_chunker factory
```

Planned modules (not built): embeddings, storage (pgvector), retrieval, reranking,
evaluation, generation, api.

Key invariant: `Document.text` is the normalized text and every chunk satisfies
`doc.text[chunk.start:chunk.end] == chunk.text`; citations will be built on these offsets.

## Milestones

| # | Roadmap step | Status |
|---|---|---|
| 1 | Repository setup and architecture | Done |
| 2 | Document ingestion | Done (txt, md, html, pdf) |
| 3 | Parsing and chunking | Done (fixed, recursive, markdown) |
| 4 | Embedding provider abstraction | Not started |
| 5 | Vector storage | Not started |
| 6 | Baseline retrieval | Not started |
| 7 | Hybrid retrieval | Not started |
| 8 | Reranking | Not started |
| 9 | Evaluation datasets and metrics | Not started |
| 10 | Retrieval experimentation | Not started |
| 11 | Generation and citations | Not started |
| 12 | API and observability | Not started |
| 13 | Integration testing | Not started |
| 14 | Documentation and deployment | Partial (README, ADR 0001; no Docker) |

Delivery schedule position: Week 1 (Foundations, Dec 3–9). On track.

## Completed tasks

- 2026-12-03: tooling (hatchling, ruff, mypy strict, pytest with warnings as errors), settings,
  Document/Chunk models, loaders for txt/md/html/pdf with typed errors, normalization pipeline,
  directory ingest with per-file failures, three chunking strategies with exact offsets,
  ingest CLI, generated PDF fixture.

## Remaining tasks

- Embedding provider abstraction + one real provider + deterministic test embedder.
- pgvector storage (docker compose), metadata filtering.
- Baseline dense retrieval, BM25/keyword retrieval, hybrid fusion.
- Reranking with configurable models.
- Evaluation dataset, Recall@K / Precision@K / MRR / NDCG, groundedness and relevance,
  experiment tracking.
- Context assembly, citations, LLM generation behind a provider abstraction.
- FastAPI API, structured logging, retries, Docker.

## Known bugs and limitations

- PDF page boundaries are not mapped to character offsets yet (no page numbers in citations).
- Setext Markdown headings (`===` / `---` underlines) are not recognised by the markdown chunker.
- No OCR (scanned PDFs are reported as empty) and no encoding detection (strict UTF-8).
- Recursive chunker overlap is built from whole pieces, so it can be shorter than configured.
- Document ids include the absolute source path, so they differ across machines.
- PDF loading is only tested against a generated Helvetica fixture.

## Test status

2026-12-03: `pytest` 264 passed (85 test functions, many parametrized, including a 40-seed
offset/coverage property test across all chunkers); `ruff check`, `ruff format --check`,
`mypy src` (strict) clean. CLI run on tests/fixtures: 4 documents, 0 failures.
Python 3.14 on Windows 11, pypdf 7.2.0.

## Important architectural decisions

- ADR 0001: src layout and module boundaries; normalization happens once at ingestion so
  chunk offsets are exact; pgvector planned for storage.
- Chunkers only select spans and never rewrite text.
- Ingestion collects per-file failures instead of aborting a directory run.

## Recommended next tasks

1. Embedding provider abstraction.
2. pgvector storage with docker compose.
3. Baseline dense retrieval, then a small evaluation dataset so later steps are measurable.

## Exact next step

Add `rag_system/embeddings/`: an `Embedder` protocol (`embed_documents`, `embed_query`,
`dimensions`, `model_name`), a deterministic hashing embedder for tests, one real provider
(local sentence-transformers or an HTTP API provider), batching, and an `embeddings` settings
group selecting the provider.
