# Project Status: rag-system

Last updated: 2027-01-02 (session 31)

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
  config.py        Settings (RAG_ env prefix, nested with __), ChunkingSettings, StorageSettings
                   (RAG_STORAGE__BACKEND memory|pgvector, DATABASE_URL as SecretStr, COLLECTION)
  models.py        Document, Chunk (deterministic ids, exact char offsets, self-validating);
                   Document.page_starts / pages_of and PageRange for PDFs
  cli.py           python -m rag_system ingest <path> | evaluate <corpus> <dataset>
                   [--strategy --chunk-size --chunk-overlap] [--k ...] [--output results.jsonl]
  ingestion/       LoaderRegistry (.txt .md .markdown .html .htm .pdf), loaders, normalize,
                   pipeline (directory ingest returns documents + per-file failures), typed errors
  chunking/        Chunker protocol, fixed / recursive / markdown strategies, build_chunker factory
  embeddings/      Embedder protocol (sync), HashingEmbedder (deterministic baseline),
                   OpenAICompatibleEmbedder (httpx, batching, retries), build_embedder,
                   embed_chunks helper, typed errors
  storage/         VectorStore protocol (upsert, search with metadata/document_id filter,
                   chunk_ids, delete, bound to one model), InMemoryVectorStore (exact cosine),
                   PgVectorStore (exact cosine in PostgreSQL, collection bound to model, dimension
                   and chunking), build_store factory (pgvector imported only when selected)
  retrieval/       Retriever protocol (base.py), DenseRetriever (embedder + store, mismatch
                   refused), BM25Retriever (in-memory inverted index, Lucene idf, no stemming),
                   HybridRetriever (reciprocal rank fusion over 2+ retrievers)
  reranking/       Reranker protocol (rerank(query, hits, top_k) -> RerankedHit with the first-stage
                   rank and score kept), LexicalCoverageReranker (deterministic term / identifier
                   coverage baseline, not a model), HttpReranker (POST {base_url}/rerank, retries,
                   typed errors), RerankingRetriever (any Retriever + Reranker, itself a Retriever),
                   build_reranker
  evaluation/      metrics (Recall@k, Precision@k, MRR, graded nDCG@k), JSONL datasets judged
                   by evidence passages, evaluate_retrieval -> RetrievalReport, experiment.py
                   (run_experiment -> ExperimentRecord with corpus/dataset fingerprints and
                   retrieval and reranking settings, schema v3; v1/v2 records still load and replay;
                   append/load JSONL); answers.py (evaluate_answers -> AnswerReport: citations scored
                   against judged evidence, no judge model; AnswerRun with corpus / dataset
                   fingerprints and settings; AnswerRunStoppedError keeps a partial report)
  generation/      ChatModel protocol (sync), OpenAICompatibleChatModel (httpx, retries, strict
                   response checks incl. finish_reason=length), ScriptedChatModel (deterministic
                   test double, not an LLM), assemble_context (rank-numbered passages under a
                   character budget, dropped passages listed), prompt with an explicit
                   insufficient-context reply, parse_citations ([n] -> chunk id + exact offsets,
                   invalid markers reported), generate_answer -> Answer, build_chat_model
  documents.py     source labels, titles, resolve_filter (source / title / media_type -> document ids)
  _http.py         RetryingPost and helpers shared by the embedding, chat and rerank clients
  corpus_index.py  build_corpus_index -> CorpusIndex (documents, retriever, skipped files), shared by
                   `ask` and `serve`; reuses a stored collection after checking its chunk ids;
                   index_corpus (embed missing chunks, skip stored ones, remove stale ones)
  api/             create_app(index, chat_model, generation): GET /health, POST /search, POST /ask,
                   GET /metrics (metrics.py: Prometheus text format, fixed label values); schemas, errors.py (all exception -> HTTP mapping), middleware.py (request id,
                   one log line per request, last-resort 500)
  observability.py JsonFormatter, configure_json_logging, request_id_var (context variable)
  cli.py           ... | ask <corpus> "<question>" [--retriever --top-k --context-chars --filter KEY=VALUE]
                   | evaluate-answers <corpus> <dataset> [--output report.json]
                   | serve <corpus> [--host --port + chunking / retriever / reranker options]
                   | index <corpus> [chunking options] (pgvector backend only)
                   | collections [--drop NAME --yes] (pgvector backend only)
                   | demo [--benchmark DIR]
  demo.py          run_demo: retrieval ranks and means, prepared answers scored (no model server)
benchmarks/driftwood/  synthetic 7-document corpus, 31 judged queries, recorded results.jsonl
```

Key invariant: `Document.text` is the normalized text and every chunk satisfies
`doc.text[chunk.start:chunk.end] == chunk.text`; citations will be built on these offsets.

## Milestones

| # | Roadmap step | Status |
|---|---|---|
| 1 | Repository setup and architecture | Done |
| 2 | Document ingestion | Done (txt, md, html, pdf) |
| 3 | Parsing and chunking | Done (fixed, recursive, markdown) |
| 4 | Embedding provider abstraction | Done (hashing + OpenAI-compatible HTTP; HTTP not run against a live service) |
| 5 | Vector storage | Done (exact in-memory store; `PgVectorStore` with exact search, tested against pgvector 0.8.1 locally and in CI, ADR 0012; selectable with `RAG_STORAGE__*` for `ask`, `evaluate-answers` and `serve`, filled once by `index`, ADR 0013; pooled connections, ADR 0013 decision 7); no ANN index, `evaluate` stays in memory |
| 6 | Baseline retrieval | Done (dense retriever over any VectorStore) |
| 7 | Hybrid retrieval | Done (BM25 + RRF hybrid, recorded on Driftwood; no semantic embedder run yet) |
| 8 | Reranking | Partial (protocol, composition, `--reranker` on `evaluate` and `ask`, lexical baseline measured on Driftwood v2; HTTP client for rerank servers, ADR 0014, tested with scripted servers only; no reranking model has run) |
| 9 | Evaluation datasets and metrics | Partial (metrics, report runner, Driftwood v1 (31 queries) and v2 (11 docs, 64 queries: v1 + 20 identifier + 13 paraphrase); answer scoring by citations, `evaluate-answers`, and optional judged groundedness and relevance (`--judge`, ADR 0018), neither yet run on a real model) |
| 10 | Retrieval experimentation | Partial (experiment records with fingerprints, `evaluate` CLI, v1: 4 dense, 2 BM25, 2 hybrid rows; v2: dense/BM25/hybrid on markdown 300/50 and recursive 1000/150; `--retriever`; v2 also has 4 reranked rows, 18 recorded rows in total; `compare` shows per query what one row gained or lost against another) |
| 11 | Generation and citations | Done in code (context assembly, cited answers with exact offsets and PDF pages (ADR 0016), `ask` CLI); chat client tested with mocked HTTP only, no live model run |
| 12 | API and observability | Partial (FastAPI `/health`, `/search`, `/ask` over an in-memory index, JSON request logs with request ids, request body limit, `/metrics` in the Prometheus text format; no ingestion endpoint) |
| 13 | Integration testing | Partial (tests drive real `serve` processes over HTTP, including a restart on a pgvector collection and all three model clients against a scripted server that fails in turn; corpus-to-answer tests with the scripted model; GitHub Actions runs every check on Ubuntu with Python 3.12 and 3.14) |
| 14 | Documentation and deployment | Partial (README with a quick start and benchmark tables, `docs/architecture.md` with two diagrams and a module table that a test keeps equal to the imports, `demo` command without a model server whose output is checked against the README, `ask` and HTTP sections, `docs/modules.md`, `CHANGELOG.md`, documentation tests, ADRs 0001-0018, `constraints.txt` with the versions CI installs, CI badge, `compose.yaml` for pgvector; no app image, no release) |

Delivery schedule position (2026-12-17): Week 3 (Advanced capabilities, Dec 17–23). Week 3's RAG items
(provider abstraction, retrieval improvements) exist in code; what Week 3 still needs is a semantic
embedder and a reranking model to run against the recorded rows; the clients for both exist, the
runs are blocked on a model server here. CI now proves the suite on
Linux and Python 3.12.

Earlier (Week 2): On track; hybrid retrieval
(Week 3) and experimentation (Week 4) are ahead of plan. As of 2026-12-11 the end-to-end path
(ingest -> BM25 -> context -> chat model -> cited answer) exists in code; it has only run against a
mocked server and the scripted double, so a live model run is the remaining Week 2 gap. Risk: pgvector needs Docker, which did not answer
on 2026-12-07 or 2026-12-08 (see Known bugs); generation needs an LLM provider and a key.

## Completed tasks

- 2026-12-17 (evening): pgvector usable end to end. `StorageSettings` (`RAG_STORAGE__BACKEND`,
  `DATABASE_URL` as `SecretStr`, `COLLECTION`; pgvector without a URL is a validation error naming
  the variable), `build_store` factory (used by the first-stage retriever, `CorpusIndex` and
  `serve`), `index` command (embeds only missing chunk ids, removes stale ones, batches of 256,
  re-run reports `added 0, already stored N`), `ask` / `evaluate-answers` / `serve` read dense
  vectors from the collection without embedding and refuse an out-of-date collection (exit 2,
  names the `index` command). Collections now record their chunking (`rag_collections.chunking`,
  added in place) and refuse other chunking like other models (`ChunkingMismatchError`).
  `VectorStore` gained `chunk_ids` / `delete`; `StorageUnavailableError` moved to `storage/base.py`
  and covers lost connections; API maps it to 503 `vector_store_unavailable`. BM25 stays in memory;
  `evaluate` stays in memory and says so. 53 new tests (10 need the database), including a real
  `serve` process restarted on a collection with every stored row unchanged (`xmin`). ADR 0013.

- 2026-12-17 (afternoon): `PgVectorStore` (`storage/pgvector.py`): one table per collection bound to its
  model and dimension, transactional upserts, jsonb metadata filters, exact cosine search with the
  ADR 0011 tie order (`COLLATE "C"`), typed errors for unreachable databases and model mismatches;
  `compose.yaml` (pgvector 0.8.1, 127.0.0.1:5442), `pgvector` extra, CI service container; 16 tests
  against a real database, including all Driftwood v2 queries compared with the in-memory store
  (6 of 640 top-10 positions reordered within near-ties caused by float4 storage); ADR 0012.
- 2026-12-17: GitHub Actions CI (`ci.yml`: ruff, ruff format, mypy, pytest on Ubuntu, Python 3.12 and
  3.14) and `.gitattributes` with `eol=lf`. Its first run failed the benchmark replay test: tied
  scores were ordered by chunk id, which hashes the absolute source path, so results changed with the
  checkout folder (reproduced locally from a copied benchmark). Ties are now ordered by
  `ranking_key` (score, chunk text, start offset, id) in the in-memory store, BM25 and hybrid; four
  recorded rows re-run and replaced, README tables updated, replay checked from a copied checkout;
  ADR 0011.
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

- 2026-12-15: HTTP API (`api/`, see architecture) and `serve` command; one error envelope with
  provider details kept out of responses (503 unreachable, 502 unusable answer); search-only mode
  without a chat model; JSON logging with request ids that reach worker threads; `corpus_index.py`
  extracted from `ask`; `build_passages` split out of `assemble_context`. New dependencies:
  fastapi, uvicorn (runtime), httpx2 (dev, needed by Starlette's test client). 45 new tests,
  ADR 0009.
- 2026-12-15: fixed `ask` ending in a `UnicodeEncodeError` (after the model had answered) when the
  answer holds characters the console or pipe encoding lacks; they are now printed escaped.

- 2026-12-16: answer evaluation (`evaluation/answers.py`, `evaluate-answers`): citation precision,
  evidence coverage, context coverage and invalid-marker share per query and as means, split by
  whether the evidence was in the context; failed queries recorded, three provider errors in a row
  end the run; `ask` and `evaluate-answers` share their setup and error reporting in `cli.py`.
  22 new tests, ADR 0010.

- 2026-12-18: `HttpReranker` (`reranking/http.py`, `--reranker http`, `RAG_RERANKING__HTTP__*`):
  one request per query with every candidate, each must be scored exactly once, ties keep the
  first-stage order; `RerankProviderError` / `RerankResponseError` handled by the CLI (exit 1) and
  the API (503 `reranker_unavailable`, 502 `reranker_error`); server settings never written to
  experiment records. The retry loop that the embedding and chat clients each had is now one
  `RetryingPost` in `_http.py`. ADR 0014.

- 2026-12-19 (session 15): answer reports record what they were measured on (`AnswerRun`: the corpus and
  dataset fingerprints of the retrieval records, chunking, retrieval, reranking, embedding, chunks,
  version) and `AnswerReport.comparable_with` refuses other content and partial runs. A run that loses
  its chat, embedding or rerank server or its database after at least one scored answer raises
  `AnswerRunStoppedError` with the report so far; `evaluate-answers` prints and writes it as `PARTIAL`
  and exits 1. 6 new test cases, ADR 0015. The fingerprint models are built by one `of()` constructor
  each, shared with `run_experiment`; recorded benchmark rows are unchanged.
- 2026-12-19 (session 16): PDF citations name their pages. `normalize_pages` returns the text
  `normalize_text` gives plus the offset of every page (`Document.page_starts`), so ids, stored
  collections and recorded rows are unchanged. `pages` is in the passage header the model sees, in
  citations, in `ask` output and in `/search` and `/ask` responses; null for formats without pages.
  27 new test cases, ADR 0016.
- 2026-12-20 (session 17): filters on document fields. `filters` in `/search` and `/ask`, and the new
  `ask --filter KEY=VALUE`, accept `source`, `title` and `media_type` next to `document_id` and chunk
  metadata. `resolve_filter` turns them into document ids, so chunks and stored collections are
  unchanged; stores accept a set of ids. 29 new test cases (one needs pgvector), ADR 0017.
- 2026-12-20 (session 18): `evaluate-answers` keeps its scores on Ctrl+C: `AnswerRunInterrupted` (a
  `KeyboardInterrupt` with the partial report), printed and written as `PARTIAL`, exit code 130. Ctrl+C in
  the other commands exits 130 with one line instead of a traceback (`serve` still shuts down through
  uvicorn). 6 new test cases, two with a real
  SIGINT; ADR 0015, decision 6.
- 2026-12-21 (session 19): resuming a partial answer run. `evaluate_answers(resume_from=...)` and
  `evaluate-answers --resume REPORT` keep the partial report's answers and ask only the rest; trailing
  failed answers are asked again. `resume_problem` refuses (exit 2, before any call) unless corpus and
  dataset hashes, chunking, retrieval, reranking, embedding, model, retriever and generation settings
  match and the scored queries are the dataset's first ones. `AnswerReport.resumed_queries` records it.
  13 new test cases; ADR 0015, decision 7.
- 2026-12-21 (session 20): `collections` command. `list_collections` and `drop_collection` in
  `storage/pgvector.py` read the registry without creating anything (an older registry without the
  chunking column still lists); the drop takes the setup advisory lock and removes table and
  registration in one transaction, also when one of the two is already gone. `collections` lists name,
  chunk count, embedding model and chunking (the configured one marked `*`); `--drop NAME` alone prints
  what it would delete and exits 2, `--drop NAME --yes` deletes. 13 new test cases (6 without a
  database, 7 against pgvector in CI); the SQL was also run by hand on a throwaway local PostgreSQL 16
  without pgvector. ADR 0013, decision 3 updated.
- 2026-12-22 (session 21): connection pool for the pgvector store. `PgVectorStore` runs its setup on a
  connection of its own (so connect errors stay immediate and specific), then takes every connection
  from a `psycopg_pool.ConnectionPool`: one at first, up to `RAG_STORAGE__POOL_SIZE` (default 5, 1-100)
  while calls overlap, each checked when handed out. A call that waits more than 30 s for a free one
  raises `StorageUnavailableError` (503 in `serve`); a closed store does too. `psycopg-pool>=3.2` added
  to the `pgvector` and `dev` extras. 10 new test cases: 6 without a database (settings, argument
  checks), 4 against pgvector in CI (three connections held at once, a full pool, 8 threads of searches
  matching one thread, 16 concurrent `/search` requests to a real `serve` on a pool of 3). Also run by
  hand on a throwaway local PostgreSQL 16 without pgvector (setup skipped): three backends at once, a
  fourth caller refused after 0.5 s, the store working again after a database restart. ADR 0013,
  decision 7.

- 2026-12-22 (session 22): request body limit for `serve`. `BodyLimitMiddleware` answers 413
  `request_too_large` above `RAG_API__MAX_BODY_BYTES` (new `ApiSettings`, default 64 KiB, 1 KiB to
  10 MiB): a too large `Content-Length` without reading the body, a chunked body as soon as it grows
  past the limit. It runs inside the request-context middleware, so a refusal has a request id and a
  log line, and it closes the connection. 10 new test cases, one against a real `serve` process
  (declared, chunked, then an accepted request). README, `.env.example`, ADR 0009 addendum.

## Remaining tasks

- A recorded run of a reranking model against the lexical baseline (needs a rerank server).
- An HNSW index measured against exact search; pgvector for `evaluate`.
- A real judge model for groundedness and relevance (`--judge` has only seen scripted verdicts), with a
  sample of its verdicts checked by hand.
- A live generation run (prompt wording and citation-following by a real model are unverified).
- Ingestion over HTTP (with the persistent store), Docker.

- 2026-12-23 (session 23): query and document prefixes for the OpenAI-compatible embedder
  (`RAG_EMBEDDINGS__QUERY_PREFIX`, `RAG_EMBEDDINGS__DOCUMENT_PREFIX`, default empty), which
  nomic-embed-text and e5 expect. They are part of `model_name` when set, so stores, pgvector
  collections and experiment and answer records tell them apart without a schema change; without prefixes
  every name stays as it was. 10 new test cases, one of them against pgvector (CI only). README,
  `.env.example` (quote the values, the final space counts), ADR 0002 addendum.

- 2026-12-28 (session 24): judged groundedness and relevance (`evaluation/judging.py`,
  `evaluate-answers --judge`): the code numbers the answer's sentences, one request returns a JSON verdict
  per sentence and whether the answer addresses the question. Scores stand beside the citation scores; an
  unusable verdict is `unjudged`, never zero; three failed judge requests in a row end the run and
  `--resume` asks the unjudged tail again. `RAG_GENERATION__JUDGE_MODEL` (default: the chat model),
  temperature 0. Reports written before still load. 33 new test cases, ADR 0018. Never run on a real model.

- 2026-12-28 (session 25): `python -m rag_system demo` (`demo.py`), the reproducible demonstration
  without a model server. One benchmark question under dense, BM25, hybrid and reranked BM25 retrieval with
  the rank of its evidence, beside each method's Recall@5 and MRR over all 64 queries, then two prepared
  answers (one with right, one with wrong citations) through the real citation parsing and scoring.
  Fixed settings, `RAG_*` ignored. 5 new test cases: the README block equals the output, and the means
  equal the recorded rows.

- 2026-12-29 (session 26): `GET /metrics` for `serve` (`api/metrics.py`), in the Prometheus text format:
  requests by method, route and status, retrieval and generation calls by outcome (count and duration sum
  each), and answers by cited / uncited / declined. The retriever and the chat model are wrapped in
  `create_app`; the pipeline is unchanged. Label values come from fixed sets only. Own implementation,
  no new dependency. 6 new test cases, and the real `serve` process test reads it. ADR 0009 addendum.

- 2026-12-29 (session 27): `python -m rag_system compare RESULTS [BASELINE CANDIDATE] [--group PREFIX]`
  (`evaluation/comparison.py`): queries whose first relevant chunk moved up or down between two recorded rows,
  counts per query-id group, and an exact sign test. The records already held the ranks, so no schema change
  and no re-run. It confirms the counts the README had for reranked BM25 (9 better, 4 worse, p = 0.27). 16 new
  test cases, one of which keeps the README block equal to the output. ADR 0004 addendum.

- 2026-12-30 (session 28): `docs/architecture.md`: the indexing and question paths as Mermaid diagrams, and what
  each module does and uses, with its ADRs. `tests/test_architecture.py` (4 test cases) compares the table with the
  imports, refuses cycles, and checks that nothing `api` reaches imports `evaluation`. That last rule was broken:
  `build_retriever` lived in `evaluation/experiment.py`, so `serve` and `ask` loaded the evaluation package. It is
  now in `corpus_index.py`; behaviour and recorded rows are unchanged. README: quick start and a plain statement of
  what has never run on a real model at the top; the module list moved below the benchmark.

- 2026-12-30 (session 29): release preparation, no tag. `CHANGELOG.md` (what works, what the benchmark says,
  what is unverified, known limits). The module inventory moved from the README to `docs/modules.md`. New
  `tests/test_documentation.py`: the README's settings table and `.env.example` against the settings classes, both
  Python examples with their printed output, links and sections of four documents, and the version. All 36 settings
  were already documented correctly. 8 new test cases; the link test of `test_architecture.py` is one of them now.

- 2027-01-01 (session 30): `tests/test_serve_models.py`: `serve` as a process with hybrid retrieval, the HTTP reranker and
  `/ask`, against one scripted server that answers as the embedding, rerank and chat servers. A full answer passes through
  all three; each of them fails in three ways (no response, HTTP 500, unusable reply), checked through the status code,
  the error type, what was still called, the log line of the request and `/metrics`; one failed request is retried
  unnoticed; each server gets only its own API key. 14 new test cases, no change in `src`. The process helper moved from
  `test_cli_serve.py` to `tests/served_process.py`.

- 2027-01-02 (session 31): `constraints.txt` with the exact version of every installed package, direct or not. CI and
  the README install with it, and CI fails if a package is installed that the file does not pin. The versions are
  those of the green CI runs of 2027-01-01 (the same on Python 3.12 and 3.14), then checked on Windows in a new
  environment. `tests/test_constraints.py` (3 test cases): every direct dependency has a pin within its range,
  and no documented install leaves the file out. No change in `src`.

## Definition of done, checked on 2026-12-30, updated 2027-01-02

| # | Point | State |
|---|---|---|
| 1 | Working end-to-end implementation | Met with scripted replies and lexical retrieval; **open** for real chat, embedding and reranking models |
| 2 | Documented architecture | Met (`docs/architecture.md`, `docs/modules.md`, ADRs 0001-0018) |
| 3 | Reproducible setup | Partly: README, pinned versions (`constraints.txt`), `compose.yaml` for the database; **open**: no image for the application |
| 4 | Automated tests of critical functions | Met (see Test status) |
| 5 | Error handling and logging | Met (typed errors, one HTTP error format, JSON logs, metrics) |
| 6 | Runnable demonstration | Met (`demo`, output compared with the README) |
| 7 | Limits and trade-offs documented | Met (`CHANGELOG.md`, this file, ADRs) |
| 8 | Complete README with examples | Met; the Python examples are run by a test |
| 9 | No placeholders for advertised functions | Met (no TODO, stub or fake provider in `src`; the hashing embedder and the lexical reranker are named as baselines) |
| 10 | Stable versioned release | **Open**: version 0.1.0, no tag (needs the owner's sign-off); no LICENSE file (the owner's choice) |

## Known bugs and limitations

- The diagrams are written by hand; only the module table is checked against the code.
- The repository has no LICENSE file, so nobody else may legally reuse the code (the owner's choice to make).

- `compare` looks at the first relevant chunk only; a query with several passages can lose recall and count as
  the same. Its sign test is not corrected for looking at several groups.

- `/metrics` has counts and duration sums only, so averages but no percentiles, and has no
  authentication, like the rest of the API. The format was checked by a test's pattern, not by a real
  Prometheus server. Retries inside the model clients are part of the generation time, not counted apart.
- The demo's question was chosen because the methods differ on it, and its answers are prepared. It reads
  the benchmark from the repository folder (`--benchmark DIR` elsewhere); a wheel does not contain it.
- Judge scores have only been produced from scripted verdicts. They depend on the judge, are not
  comparable across judges, and the default (the chat model grading itself) is likely lenient. The sentence
  splitter is a rule: an abbreviation before a capital letter splits a sentence early. The judge runs on
  the same server as the chat model.
- Embedding prefixes are not guessed from the model name: leaving them out for a model that needs them
  gives worse rankings and no error. Changing only the query prefix also means indexing again. No model
  has run with them.

- Document and chunk ids hash the absolute source path, so ids (not rankings, see ADR 0011) differ
  between machines and folders.
- Answer evaluation scores citations, not wording: a false sentence citing the right passage scores
  full marks, and evidence the dataset does not list lowers citation precision. It has only scored
  scripted replies. A resumed report can mix answers from two sessions; a model replaced on the server
  under the same name in between is not detected.

- HTTP API: no authentication or rate limit (binds to 127.0.0.1 by default); with
  the memory backend the index is rebuilt on every start (the pgvector backend reuses the stored
  vectors but still reads and chunks the corpus, and rebuilds BM25); each `/ask` holds a worker thread for as long as
  the chat model takes; `/health` does not check the chat server; `/ask` has never had a live model
  behind it. JSON logs are used by `serve` only, the other commands keep plain text.

- `HttpReranker` has never talked to a real rerank server; the request shape follows the public
  documentation of Jina, Cohere, vLLM and llama.cpp. Hugging Face TEI uses another shape and is not
  supported. All candidates go in one request, with no token limit check. `ask` and `serve` fail
  when the rerank server does; they do not fall back to the first-stage order.
- The only reranker that has been measured is a lexical baseline and it is not a general improvement. Driftwood v2,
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

- PDF page numbers are physical positions (printed page labels are not read), `filters` cannot select
  by page, and they were only checked against PDFs generated by the tests.
- Setext Markdown headings (`===` / `---` underlines) are not recognised by the markdown chunker.
- No OCR (scanned PDFs are reported as empty) and no encoding detection (strict UTF-8).
- Recursive chunker overlap is built from whole pieces, so it can be shorter than configured.
- Document ids include the absolute source path, so they differ across machines.
- The OpenAI-compatible embedder is tested only with `httpx.MockTransport`; it has not been
  run against OpenAI, Ollama, vLLM or LM Studio (no API key or local server in this
  environment).
- No per-input token-limit handling for embeddings; `close()` is not part of the `Embedder` protocol.
- PDF loading is only tested against a generated Helvetica fixture.
- Docker ran on 2026-12-17 after the user started Docker Desktop (it had not answered on 2026-12-07
  and 2026-12-08). Other container stacks run on this PC: never restart Docker or touch them
  unattended; the pgvector container is `rag-system-pgvector-1` on 127.0.0.1:5442. If Docker does
  not answer, the pgvector tests are skipped locally and still run in CI.
- The Driftwood benchmark is small and synthetic; 1000-character chunks score higher partly
  because the corpus is only 13 chunks at that size.
- `InMemoryVectorStore` is O(chunks x dimensions) per query in pure Python.
- Filters are exact and case-sensitive (no prefix, list or range), and a misspelled key matches nothing
  instead of being refused.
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
- pgvector scores are single precision: exact in-memory ties can come back in another order (ADR
  0012). No ANN index.
- A pgvector collection is bound to one embedding model and one chunking; other settings need
  another `RAG_STORAGE__COLLECTION`, or `collections --drop` and a new `index` (no `--replace`). Running `index`
  while `serve` is up can make it return chunks of files it did not load; restart `serve` after
  re-indexing. Collections created before the chunking column record the chunking of the first
  opener that states one.
- BM25 is in-memory only and rebuilt per process from the corpus files (also with the pgvector
  backend, ADR 0013); no persistence or incremental deletes API.

- CI installs `constraints.txt` only, so a new release of a dependency that breaks something is noticed when the
  file is refreshed, not before. The build backend (hatchling) is not pinned, and the pins carry no hashes.

## Test status

2027-01-02 (session 31): `pytest` 903 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as parallel
parts; ruff, ruff format, mypy (69 source files) clean, all on the versions in `constraints.txt`. No live model run.

2027-01-01 (session 30): `pytest` 900 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as three parallel parts; ruff, ruff format, mypy (69 source files) clean. No live model run.

2026-12-30 (session 29): `pytest` 886 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as parallel parts; ruff, ruff format, mypy (69 source files) clean. No live model run.

2026-12-30 (session 28): `pytest` 879 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as eight parallel parts; ruff, ruff format, mypy (69 source files) clean. No live model run.

2026-12-29 (session 27): `pytest` 875 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as parallel parts; ruff, ruff format, mypy (69 source files) clean. No live model run.

2026-12-29 (session 26): `pytest` 859 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as three parallel parts; ruff, ruff format, mypy (68 source files) clean. No live model run.

2026-12-28 (session 25): `pytest` 853 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as three parallel parts; ruff, ruff format, mypy (67 source files) clean; `python -m
rag_system demo` exits 0. No live model run.

2026-12-28 (session 24): `pytest` 848 passed and 39 skipped (pgvector, Docker Desktop not running; CI runs
them), run as four parallel parts; ruff, ruff format, mypy (66 source files) clean. No live model run.

2026-12-23 (session 23): `pytest` 815 passed and 39 skipped (pgvector, Docker Desktop not running; CI
runs them), run as four parallel parts; ruff, ruff format, mypy (65 source files) clean. No live model
run.

2026-12-22 (session 22): `pytest` 806 passed and 38 skipped (pgvector, Docker Desktop not running; CI
runs them); ruff, ruff format, mypy (65 source files) clean. No live model run.

2026-12-22 (session 21): `pytest` 796 passed and 38 skipped (pgvector, Docker Desktop not running; CI
runs them, the 4 new pool tests included); ruff, ruff format, mypy (65 source files) clean. No live
model run.

2026-12-21 (session 20): `pytest` 790 passed and 34 skipped (pgvector, Docker Desktop not running; CI
runs them, the 7 new `collections` database tests included); ruff, ruff format, mypy (65 source files)
clean. No live model run.

2026-12-21 (session 19): `pytest` 784 passed and 27 skipped (pgvector, Docker Desktop not running; CI
runs them); ruff, ruff format, mypy (65 source files) clean. No live model run.

2026-12-20 (session 18): `pytest` 771 passed and 27 skipped (pgvector, Docker Desktop not running; CI
runs them); ruff, ruff format, mypy (65 source files) clean; benchmark replay unchanged. No live model
run.

2026-12-20 (session 17): `pytest` 765 passed and 27 skipped (pgvector, Docker Desktop not running; CI
runs them, the new set-of-ids query included); ruff, ruff format, mypy (65 source files) clean;
benchmark replay unchanged. No live model run.

2026-12-19 (session 16): `pytest` 737 passed and 26 skipped (pgvector, Docker Desktop not running; CI
runs them); ruff, ruff format, mypy (64 source files) clean; benchmark replay unchanged. A one-off
random check of 200,000 page lists found no case where `normalize_pages` and `normalize_text` differ.
No live model run.

2026-12-19 (session 15): `pytest` 710 passed and 26 skipped (the pgvector tests: Docker Desktop was not
running, so they did not run locally; CI runs them on every push); ruff, ruff format, mypy (64 source files) clean. The
benchmark replay test passes, so every recorded row is unchanged. No live model run.

2026-12-18 (session 14): `pytest` 730 passed with `PGVECTOR_TEST_DSN` set (pgvector container), 704
passed and 26 skipped without it; ruff, ruff format, mypy (64 source files) clean. The reranker ran
against mocked and localhost servers only, never a reranking model.

2026-12-18 (session 13): the persistent-index change (written in the 2026-12-17 evening session,
which ended before committing; reviewed, re-checked and committed on 2026-12-18) with one README
paragraph re-wrapped. `pytest` 702 passed with `PGVECTOR_TEST_DSN` set (pgvector container), 676
passed and 26 skipped without it; ruff, ruff format, mypy (62 source files) clean. `index` re-run by
hand on Driftwood v1 in a throwaway collection (13 added, then 0 added / 13 already stored, other
chunking refused with exit 2; collection dropped afterwards).

2026-12-17 (evening): `pytest` 702 passed with `PGVECTOR_TEST_DSN` set (pgvector container), 676
passed and 26 skipped without it; ruff, ruff format, mypy (62 source files) clean. `index` run by
hand on Driftwood v2 (93 chunks added, then 0 added / 93 already stored; other chunking refused).

2026-12-17 (afternoon): `pytest` 649 passed with `PGVECTOR_TEST_DSN` set (pgvector container), 633
passed and 16 skipped without it; ruff, ruff format, mypy (61 source files) clean.

2026-12-17: `pytest` 633 passed locally (Windows, Python 3.14); `ruff check`, `ruff format --check`,
`mypy src` (strict, 60 source files) clean; benchmark replay test also passes from a copy of the repo
in another folder. CI on GitHub (Ubuntu, 3.12 and 3.14): see the Actions tab; result of the push with
this fix is in the session log of ENGINEERING_ROADMAP.md.

2026-12-16: `pytest` 631 passed; `ruff check`, `ruff format --check`, `mypy src` (strict, 60 source
files) clean. No live model run (no model server or key on this PC).

2026-12-15: `pytest` 609 passed, including one that starts `python -m rag_system serve` and calls it
over HTTP; `ruff check`, `ruff format --check`, `mypy src` (strict, 59 source files) clean. No live
model run (no model server or key on this PC).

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

- ADR 0014: every candidate must be scored once or the call fails; no silent fallback to the first
  stage; the server group is excluded from settings dumps and the record keeps the model's name.

- ADR 0009: the app factory takes a finished index and `serve` builds it, so startup problems are
  exit codes; no `/ingest` until there is a persistent store; unreachable provider = 503, bad
  provider answer = 502, details only in the log; questions and answers are never logged.

- ADR 0011: score ties are ordered by chunk text, then offset, then id (`ranking_key`), never by id
  alone, because ids hash the absolute path; recorded rows must replay in any folder.
- ADR 0010: answers are scored by their citations against judged evidence, split by whether the
  evidence reached the model; undefined scores are None; no results row until a real model made it.

- ADR 0012: pgvector store with exact search, one table per collection bound to its model, ADR 0011
  tie order with `COLLATE "C"`, single-precision near-ties measured rather than hidden.
- ADR 0013: `index` embeds a corpus into a collection once (missing ids only, stale ones removed);
  `ask` / `serve` only read and refuse an out-of-date collection; collections refuse other
  chunking; only dense vectors come from the database, BM25 and documents from the files;
  `evaluate` stays in memory.

- ADR 0006: a new benchmark version instead of editing v1 (recorded rows name v1's fingerprints);
  v2 is a strict superset of v1; query intent encoded in the id prefix and checked by tests.

- ADR 0016: pages are looked up from the document when passages are built, not stored on chunks, so
  existing pgvector collections need no re-index.
- ADR 0017: document fields in a filter are resolved to document ids before retrieval, for the same
  reason; a filter takes the value a response shows.

## Recommended next tasks

1. A Dockerfile for `serve` (Docker runs on this PC when the user has Docker Desktop open).
2. Live `ask` and `evaluate-answers` runs against Ollama once a model server exists here (user
   action); the answer report now holds what a recorded result needs.
3. Recorded rows for a reranking model (`--reranker http`) and a semantic embedder, compared with
   the lexical rows, once a server for them runs here.
4. An HNSW index measured against exact search on a pgvector collection, then ingestion over HTTP
   into the persistent store (`index` logic behind an endpoint).

## Exact next step

(Carried over: Docker Desktop was not running on 2027-01-02 either. The previous fallback, pinned versions in
`constraints.txt`, is done. Without Docker no gap is left that needs neither a model nor the owner, so a session
without a commit is the right outcome then. The image should install with `-c constraints.txt`.)

Add a `Dockerfile` (Python 3.12 slim, non-root user, `pip install ".[pgvector]"`, no dev
dependencies) whose default command serves the Driftwood v2 corpus, copied into the image, on
`0.0.0.0:8000`, with a health check on `GET /health`, and a `.dockerignore`. Add a CI job that builds
the image, starts it, waits for it to be healthy and checks one `/search` response. Document a
mounted corpus folder and the fact that the API has no authentication (publish the port on
127.0.0.1 only). agent-orchestrator's `Dockerfile` and CI job are the pattern. CI runs on Ubuntu
only; Windows is the development machine, where every session runs the suite.
