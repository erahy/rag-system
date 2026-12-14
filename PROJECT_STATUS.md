# Project Status: rag-system

Last updated: 2026-12-14 (session 8)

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
  retrieval/       Retriever protocol (base.py), DenseRetriever (embedder + store, mismatch
                   refused), BM25Retriever (in-memory inverted index, Lucene idf, no stemming),
                   HybridRetriever (reciprocal rank fusion over 2+ retrievers)
  reranking/       Reranker protocol (rerank(query, hits, top_k) -> RerankedHit with the first-stage
                   rank and score kept), LexicalCoverageReranker (deterministic term / identifier
                   coverage baseline, not a model), RerankingRetriever (any Retriever + Reranker,
                   itself a Retriever), build_reranker
  evaluation/      metrics (Recall@k, Precision@k, MRR, graded nDCG@k), JSONL datasets judged
                   by evidence passages, evaluate_retrieval -> RetrievalReport, experiment.py
                   (run_experiment -> ExperimentRecord with corpus/dataset fingerprints and
                   retrieval and reranking settings, schema v3; v1/v2 records still load and replay;
                   append/load JSONL)
  generation/      ChatModel protocol (sync), OpenAICompatibleChatModel (httpx, retries, strict
                   response checks incl. finish_reason=length), ScriptedChatModel (deterministic
                   test double, not an LLM), assemble_context (rank-numbered passages under a
                   character budget, dropped passages listed), prompt with an explicit
                   insufficient-context reply, parse_citations ([n] -> chunk id + exact offsets,
                   invalid markers reported), generate_answer -> Answer, build_chat_model
  _http.py         retry helpers shared by the embedding and chat clients
  cli.py           ... | ask <corpus> "<question>" [--retriever --top-k --context-chars]
benchmarks/driftwood/  synthetic 7-document corpus, 31 judged queries, recorded results.jsonl
```

Planned modules (not built): pgvector store, api.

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
| 7 | Hybrid retrieval | Done (BM25 + RRF hybrid, recorded on Driftwood; no semantic embedder run yet) |
| 8 | Reranking | Partial (protocol, composition, `--reranker` on `evaluate` and `ask`, lexical baseline measured on Driftwood v2; no model-backed reranker) |
| 9 | Evaluation datasets and metrics | Partial (metrics, report runner, Driftwood v1 (31 queries) and v2 (11 docs, 64 queries: v1 + 20 identifier + 13 paraphrase); no answer metrics) |
| 10 | Retrieval experimentation | Partial (experiment records with fingerprints, `evaluate` CLI, v1: 4 dense, 2 BM25, 2 hybrid rows; v2: dense/BM25/hybrid on markdown 300/50 and recursive 1000/150; `--retriever`; v2 also has 4 reranked rows, 18 recorded rows in total) |
| 11 | Generation and citations | Done in code (context assembly, cited answers with exact offsets, `ask` CLI); chat client tested with mocked HTTP only, no live model run |
| 12 | API and observability | Not started |
| 13 | Integration testing | Not started |
| 14 | Documentation and deployment | Partial (README with v1 and v2 benchmark tables and an `ask` section, ADRs 0001-0008; no Docker) |

Delivery schedule position: Week 2 (Core functionality, Dec 10–16). On track; hybrid retrieval
(Week 3) and experimentation (Week 4) are ahead of plan. As of 2026-12-11 the end-to-end path
(ingest -> BM25 -> context -> chat model -> cited answer) exists in code; it has only run against a
mocked server and the scripted double, so a live model run is the remaining Week 2 gap. Risk: pgvector needs Docker, which did not answer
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

- 2026-12-09: `retrieval/keyword.py` (BM25, k1/b configurable, NFKC + casefold tokenizer, zero
  scores not returned, filters restrict results but not statistics), `retrieval/hybrid.py`
  (RRF, k = 60, candidate depth 50, ties by chunk id), `Retriever` protocol moved to
  `retrieval/base.py`, `ExperimentRecord.retrieval` settings (schema v2, v1 rows still load and
  replay), `evaluate --retriever dense|bm25|hybrid` with `--bm25-k1 --bm25-b --rrf-k
  --candidate-depth`, four recorded BM25/hybrid rows, ADR 0005.

- 2026-12-10: Driftwood v2 benchmark (`benchmarks/driftwood/v2/`): v1's 7 documents byte-identical
  plus 4 invented identifier-heavy documents (error codes, CLI flags, `driftwood.toml` keys,
  upgrade notes), 64 judged queries (31 v1 + 20 `id-` + 13 `para-`), six recorded rows; tests
  enforce v1 ⊂ v2, identifier presence for `id-` queries and zero word overlap for `para-`
  queries, and replay every v1 and v2 row exactly; ADR 0006.

- 2026-12-11: generation package (see architecture), `generation` settings group
  (`RAG_GENERATION__*`, Ollama-style default base URL, SecretStr key), `ask` CLI command (BM25 by
  default, exit 2 when no model is configured or the server is unreachable, exit 1 on server
  errors, sources relative to the corpus folder), `_http.py` retry helpers now shared with the
  embedder (error details mask an echoed key), `build_retriever` made public, 77 new tests,
  ADR 0007. Chosen over the planned reranker because the Week 2 milestone is a basic end-to-end
  path; reranking moves to next.

- 2026-12-14: `reranking` package (see architecture), `RerankingSettings` (`RAG_RERANKING__*`),
  `--reranker lexical_coverage --rerank-depth N` on `evaluate` and `ask` (off by default; depth
  without a reranker exits 2), `ExperimentRecord.reranking` (schema v3), four reranked rows recorded
  on Driftwood v2 through the CLI with default settings (depth 20, identifier weight 2, nothing
  tuned afterwards), earlier rows byte-identical, replay test extended, 54 new tests, ADR 0008.

## Remaining tasks

- A model-backed reranker (cross-encoder or an HTTP rerank endpoint) with typed provider errors.
- pgvector storage (docker compose) implementing VectorStore; document-level metadata filters.
- Answer groundedness and relevance metrics (retrieval set is now 64 queries on v2).
- A live generation run (prompt wording and citation-following by a real model are unverified).
- Answer groundedness / citation-correctness metrics over the benchmark.
- FastAPI API, structured logging, retries, Docker.

## Known bugs and limitations

- The only reranker is a lexical baseline and it is not a general improvement. Driftwood v2,
  BM25 markdown 300/50: MRR 0.630 -> 0.660 and R@1 0.477 -> 0.531, but R@5 0.750 -> 0.727;
  recursive 1000/150: MRR 0.671 -> 0.686, R@5 0.828 -> 0.805. It helps identifier queries (`id-`
  MRR about 0.77 -> 0.90) and hurts the natural-language v1 queries, because coverage has no idf
  (common words count like rare ones). Paraphrase queries stay at the floor. Reranked hybrid gains
  more (MRR +0.126 / +0.090) but never beats reranked BM25. One query moves a mean by 0.016.
- Reranker details: no term frequency or stemming; a hyphen is a word boundary, so `--max-jobs`
  also matches inside `--max-jobs-total`; a bare number in a question counts as an identifier;
  depth 20 is a real cut-off only on the 93-chunk markdown runs; depth and weight were not varied;
  no reranked rows on v1 or for dense.

- Generation has never run against a live chat server (no Ollama, no API key on this PC); only
  `httpx.MockTransport` and `ScriptedChatModel`. Whether real models follow the `[n]` format is
  unknown. The context budget counts characters, not tokens. A truncated reply
  (`finish_reason=length`) is an error rather than a partial answer.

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
- Hybrid currently scores below BM25 alone on Driftwood (markdown 300/50: MRR 0.587 vs 0.756),
  because the only embedder available is the token-hashing baseline, which adds noise rather
  than semantics. Hybrid has not been measured with a semantic embedder (none available here).
- The hybrid candidate depth (50) exceeds the benchmark's chunk counts (46 and 13), so every
  recorded hybrid run fuses full rankings; depth has not been exercised as a cut-off.
- Driftwood v2 (markdown 300/50): BM25 R@5 0.750 / MRR 0.630, hybrid 0.625 / 0.509, dense-hashing
  0.469 / 0.346. Every method is near the floor on the 13 `para-` queries (best R@5 0.231),
  which only a semantic embedder can address; one `para-` query moves that group's mean by ~0.077.
- Query type in v2 is carried only by the id prefix (`id-` / `para-`), because the dataset
  format rejects extra fields; the tests enforce what each prefix promises.
- PostgreSQL 16 is installed natively on this PC, but without the pgvector extension, so it is
  not a Docker-free route yet.
- BM25 is in-memory only and rebuilt per process; no persistence or incremental deletes API.

## Test status

2026-12-14: `pytest` 563 passed; `ruff check`, `ruff format --check`, `mypy src` (strict,
52 source files) clean. `evaluate --reranker lexical_coverage` run for the four new v2 rows; all 18
recorded rows replay exactly. No live model run (no model server or key on this PC).

2026-12-11: `pytest` 509 passed; `ruff check`, `ruff format --check`, `mypy src` (strict,
47 source files) clean. README Python generation example run (scripted model); `ask` against a
closed port exits 2 without a traceback. No live model run.

2026-12-10: `pytest` 432 passed; `ruff check`, `ruff format --check`, `mypy src` (strict,
36 source files) clean. `evaluate` run for the six v2 rows; all 14 recorded rows replay exactly.

2026-12-09: `pytest` 425 passed; `ruff check`, `ruff format --check`, `mypy src` (strict,
36 source files) clean. `evaluate --retriever bm25|hybrid` run for the four recorded rows.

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
- ADR 0005: BM25 tokenizer without stemming (identifiers and error codes stay intact); Lucene
  idf; RRF instead of score blending (no score calibration across retrievers); retrieval
  settings stored in experiment records.

- ADR 0007: sync `ChatModel` like `Embedder`; passages numbered by rank and cut at the first one
  over the budget (numbers = ranks, no gaps); no model call without context; invalid citation
  markers reported, not dropped; truncated replies rejected; scripted double not offered by the CLI.

- ADR 0008: rerankers work over retrieved hits and only reorder candidates; reranking is off by
  default and switched on per command; `retrieval` in a record still describes the first stage, so
  a reranked row is compared with the row that has equal `retrieval` and `chunking`; the identifier
  rule was fixed before the runs and is not the benchmark's own `id-` pattern.

- ADR 0006: a new benchmark version instead of editing v1 (recorded rows name v1's fingerprints);
  v2 is a strict superset of v1; query intent encoded in the id prefix and checked by tests.

## Recommended next tasks

1. FastAPI service (`/health`, `/ingest`, `/search`, `/ask`) over the existing pipeline with typed
   request / response models and structured request logging (roadmap step 12).
2. A model-backed reranker behind the `Reranker` protocol (an OpenAI-compatible / Jina-style HTTP
   rerank endpoint, mocked-transport tests), measured against the lexical baseline once a server
   exists.
3. A live `ask` run against Ollama once a model server exists here (user action), then
   answer-quality evaluation (citation correctness, groundedness) over the Driftwood queries.
4. pgvector store implementing `VectorStore` once Docker runs (or pgvector is added to the native
   PostgreSQL 16).

## Exact next step

Add `src/rag_system/api/` with a FastAPI app factory `create_app(settings)`: an index built at
startup from a configured corpus folder (ingest -> chunk -> BM25 by default, the retriever and
optional reranker from settings), `GET /health`, `POST /search` (query, top_k, filters -> hits with
source, offsets and scores) and `POST /ask` (-> answer, citations; 503 with a clear body when the
chat model is unreachable). Typed errors map to HTTP statuses in one place; every request gets a
request id and one structured JSON log line. Test with FastAPI's TestClient and `ScriptedChatModel`
injected through the factory; add `fastapi` and `uvicorn` as dependencies and a
`python -m rag_system serve` command.
