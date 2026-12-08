# Project Status: rag-system

Last updated: 2026-12-08 (session 4)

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
  cli.py           python -m rag_system ingest <path> | evaluate <corpus> <dataset>
                   [--strategy --chunk-size --chunk-overlap] [--k ...] [--output results.jsonl]
  ingestion/       LoaderRegistry (.txt .md .markdown .html .htm .pdf), loaders, normalize,
                   pipeline (directory ingest returns documents + per-file failures), typed errors
  chunking/        Chunker protocol, fixed / recursive / markdown strategies, build_chunker factory
  embeddings/      Embedder protocol (sync), HashingEmbedder (deterministic baseline),
                   OpenAICompatibleEmbedder (httpx, batching, retries), build_embedder,
                   embed_chunks helper, typed errors
  storage/         VectorStore protocol (upsert, search with metadata/document_id filter,
                   bound to one model), InMemoryVectorStore (exact cosine)
  retrieval/       Retriever protocol, DenseRetriever (embedder + store, mismatch refused)
  evaluation/      metrics (Recall@k, Precision@k, MRR, graded nDCG@k), JSONL datasets judged
                   by evidence passages, evaluate_retrieval -> RetrievalReport, experiment.py
                   (run_experiment -> ExperimentRecord with corpus/dataset fingerprints,
                   append/load JSONL results)
benchmarks/driftwood/  synthetic 7-document corpus, 31 judged queries, recorded results.jsonl
```

Planned modules (not built): pgvector store, keyword/hybrid retrieval, reranking,
generation, api.

Key invariant: `Document.text` is the normalized text and every chunk satisfies
`doc.text[chunk.start:chunk.end] == chunk.text`; citations will be built on these offsets.

## Milestones

| # | Roadmap step | Status |
|---|---|---|
| 1 | Repository setup and architecture | Done |
| 2 | Document ingestion | Done (txt, md, html, pdf) |
| 3 | Parsing and chunking | Done (fixed, recursive, markdown) |
| 4 | Embedding provider abstraction | Done (hashing + OpenAI-compatible HTTP; HTTP not run against a live service) |
| 5 | Vector storage | Partial (VectorStore protocol + exact in-memory store; pgvector blocked on Docker this session) |
| 6 | Baseline retrieval | Done (dense retriever over any VectorStore) |
| 7 | Hybrid retrieval | Not started |
| 8 | Reranking | Not started |
| 9 | Evaluation datasets and metrics | Partial (metrics, report runner, committed Driftwood benchmark with 31 queries; no answer metrics) |
| 10 | Retrieval experimentation | Partial (experiment records with fingerprints, `evaluate` CLI, 4 recorded dense baselines comparing chunkers; no hybrid/rerank runs yet) |
| 11 | Generation and citations | Not started |
| 12 | API and observability | Not started |
| 13 | Integration testing | Not started |
| 14 | Documentation and deployment | Partial (README with benchmark table, ADRs 0001-0004; no Docker) |

Delivery schedule position: Week 1 (Foundations, Dec 3–9). On track for retrieval and evaluation,
ahead on experimentation (planned for Week 4). Risk: pgvector needs Docker, which did not answer
on 2026-12-07 or 2026-12-08 (see Known bugs); generation needs an LLM provider and a key.

## Completed tasks

- 2026-12-03: tooling (hatchling, ruff, mypy strict, pytest with warnings as errors), settings,
  Document/Chunk models, loaders for txt/md/html/pdf with typed errors, normalization pipeline,
  directory ingest with per-file failures, three chunking strategies with exact offsets,
  ingest CLI, generated PDF fixture.
- 2026-12-04: embeddings module: `Embedder` protocol, deterministic BLAKE2b feature-hashing
  embedder (identical across processes, verified by a subprocess test), OpenAI-compatible
  HTTP provider (batching, order by `index`, strict response validation, retries on
  429/5xx/transport errors with capped backoff and `Retry-After`, `SecretStr` key never
  logged), `embeddings` settings group and factory, ADR 0002.
- 2026-12-07: `storage` (VectorStore protocol, exact InMemoryVectorStore with metadata and
  document filters, model/dimension binding), `retrieval` (Retriever protocol, DenseRetriever),
  `evaluation` (Recall/Precision/MRR/nDCG with hand-checked tests, JSONL datasets judged by
  evidence passages, `evaluate_retrieval` report with found/missed passages), first pinned
  baseline on the fixture corpus, ADR 0003.
- 2026-12-08: `benchmarks/driftwood` (synthetic corpus written for the repo, md/txt/html, 31
  paraphrased queries with graded evidence passages), `evaluation/experiment.py`
  (`run_experiment`, `ExperimentRecord` with content fingerprints stable across line endings and
  folders, `comparable_with`, JSONL append/load, no absolute paths in records), `evaluate` CLI
  command, four recorded dense baselines (recursive 1000/150 and recursive/fixed/markdown
  300/50), a test that re-runs every recorded baseline and requires identical metrics, ADR 0004.

## Remaining tasks

- pgvector storage (docker compose) implementing VectorStore; document-level metadata filters.
- BM25/keyword retrieval, hybrid fusion (measured against the dense baseline).
- Reranking with configurable models.
- A larger evaluation set (31 queries: one query moves a mean by ~0.03); answer groundedness
  and relevance.
- Context assembly, citations, LLM generation behind a provider abstraction.
- FastAPI API, structured logging, retries, Docker.

## Known bugs and limitations

- PDF page boundaries are not mapped to character offsets yet (no page numbers in citations).
- Setext Markdown headings (`===` / `---` underlines) are not recognised by the markdown chunker.
- No OCR (scanned PDFs are reported as empty) and no encoding detection (strict UTF-8).
- Recursive chunker overlap is built from whole pieces, so it can be shorter than configured.
- Document ids include the absolute source path, so they differ across machines.
- The OpenAI-compatible embedder is tested only with `httpx.MockTransport`; it has not been
  run against OpenAI, Ollama, vLLM or LM Studio (no API key or local server in this
  environment).
- Embeddings are not wired into the CLI; no per-input token-limit handling, no
  model-specific query/document prefixes, `close()` is not part of the `Embedder` protocol.
- PDF loading is only tested against a generated Helvetica fixture.
- Docker Desktop did not start its engine on 2026-12-07 (processes up, no engine pipe after
  ~40 min), and `docker info` again gave no answer within 60 s on 2026-12-08. The known fix on
  this PC (kill Docker, rename `%LOCALAPPDATA%/Docker/run` and `docker-secrets-engine` aside,
  restart) was not applied by the unattended sessions because it also restarts other local
  container stacks on this machine; it needs the user present or an explicit go-ahead in a live
  session.
- The Driftwood benchmark is small and synthetic; 1000-character chunks score higher partly
  because the corpus is only 13 chunks at that size.
- `InMemoryVectorStore` is O(chunks x dimensions) per query in pure Python.
- Metadata filters are exact-match on chunk metadata (plus `document_id`) only.
- An evidence passage split across two chunks is found in neither; passages must be shorter
  than the smallest chunk size under test.
- The hashing embedder does no stemming ("finds" and "find" are different tokens).

## Test status

2026-12-08: `pytest` 383 passed; `ruff check`, `ruff format --check`, `mypy src` (strict,
33 source files) clean. The `evaluate` command was run for the four recorded baselines.

2026-12-07: `pytest` 365 passed; `ruff check`, `ruff format --check`, `mypy src` (strict,
32 source files) clean. The README evaluation example was run.

2026-12-04: `pytest` 334 passed; `ruff check`, `ruff format --check`, `mypy src` (strict,
23 source files) clean. httpx 0.29.0.

2026-12-03: `pytest` 264 passed (85 test functions, many parametrized, including a 40-seed
offset/coverage property test across all chunkers); `ruff check`, `ruff format --check`,
`mypy src` (strict) clean. CLI run on tests/fixtures: 4 documents, 0 failures.
Python 3.14 on Windows 11, pypdf 7.2.0.

## Important architectural decisions

- ADR 0001: src layout and module boundaries; normalization happens once at ingestion so
  chunk offsets are exact; pgvector planned for storage.
- Chunkers only select spans and never rewrite text.
- Ingestion collects per-file failures instead of aborting a directory run.
- ADR 0002: synchronous `Embedder` protocol; dimensions are configured and enforced on
  every response; one OpenAI-compatible HTTP client covers hosted and local servers.
- ADR 0003: VectorStore bound to one embedding model; exact in-memory search as the reference;
  relevance judged by evidence passages (portable across machines and chunkers); nDCG credits
  each passage once.
- ADR 0004: self-written benchmark corpus; experiment records with content fingerprints and a
  comparability check; append-only JSONL results; recorded hashing baselines are a regression
  test; experiments use exact in-memory search.

## Recommended next tasks

1. BM25 keyword retriever behind the `Retriever` protocol and a reciprocal-rank-fusion hybrid
   retriever, each recorded on the Driftwood benchmark next to the dense baselines (add
   `--retriever dense|bm25|hybrid` to `evaluate`).
2. pgvector store implementing `VectorStore` (docker compose, integration tests that skip without
   `RAG_DATABASE_URL`) once Docker runs on this machine.
3. Grow the benchmark (more documents with exact identifiers and error codes, ~60 queries) so
   differences between retrievers are larger than one query's weight.

## Exact next step

Add `rag_system/retrieval/keyword.py`: a `BM25Retriever` (k1 = 1.2, b = 0.75, a small tokenizer
shared with nothing else: casefold, split on non-alphanumerics, no stemming) that indexes chunks
in memory and implements `Retriever` (including the metadata filter); then
`rag_system/retrieval/hybrid.py` with reciprocal rank fusion (k = 60) over any two retrievers.
Add `--retriever` to `evaluate`, record BM25 and hybrid on `markdown 300/50` next to the dense
row, and update the README table with the measured differences.
