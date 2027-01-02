# rag-system

[![CI](https://github.com/erahy/rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/erahy/rag-system/actions/workflows/ci.yml)

A modular retrieval-augmented generation (RAG) system: ingestion, chunking, embeddings, dense, keyword and
hybrid retrieval, reranking, cited answers, an HTTP API, and an evaluation that measures each step on a
committed benchmark.

- **Citations are checked.** Every `[n]` in an answer must name a passage that was sent to the model, and
  resolves to a document, exact characters and PDF pages. Made-up markers are reported.
- **Improvements are measured.** 18 recorded retrieval runs over two judged query sets (31 and 64
  queries) can be replayed exactly, and `compare` shows per query what one gained or lost against another.
  Where a step does not help, the tables say so.
- **Providers are configuration.** Embedding and chat models are reached through OpenAI-compatible HTTP
  endpoints and rerankers through the common `/rerank` one; vectors live in memory or in PostgreSQL with pgvector.

**Not yet proven:** no real language, embedding or reranking model has run in this repository. Those clients are
tested against mocked and scripted servers, and the recorded numbers come from BM25 and from simple baselines
that are not trained models. See [CHANGELOG.md](CHANGELOG.md) for what works and what is unverified.

## Quick start

Needs Python 3.12 or newer, and no model server, database or key:

```powershell
git clone https://github.com/erahy/rag-system
cd rag-system
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]" -c constraints.txt
.venv\Scripts\python -m rag_system demo
```

The [demo](#demo-without-a-model-server) compares four retrieval methods on one question and scores two prepared
answers. From there: [ask a question with a local model](#answering-questions-with-citations),
[serve it over HTTP](#serving-over-http), or read [how it is built](docs/architecture.md).

## Setup

Requires Python 3.12 or newer (CI runs ruff, mypy and pytest on Ubuntu with 3.12 and 3.14).

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]" -c constraints.txt
```

On Linux or macOS use `.venv/bin/python` instead of `.venv\Scripts\python`.

`constraints.txt` pins the versions the checks last passed with, and CI installs the same ones. Without
`-c constraints.txt`, pip takes the newest versions that the ranges in `pyproject.toml` allow.

Copy `.env.example` to `.env` to change the defaults.

The pgvector store and its tests need a PostgreSQL with pgvector. `compose.yaml` starts one on
127.0.0.1:5442 (local-only credentials `rag` / `rag`); the tests are skipped unless
`PGVECTOR_TEST_DSN` is set, and CI runs them against a service container:

```powershell
docker compose up -d --wait
$env:PGVECTOR_TEST_DSN = "postgresql://rag:rag@127.0.0.1:5442/rag"
.venv\Scripts\python -m pytest tests/test_storage_pgvector.py tests/test_cli_index.py tests/test_cli_collections.py
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_CHUNKING__STRATEGY` | `recursive` | `fixed`, `recursive` or `markdown` |
| `RAG_CHUNKING__CHUNK_SIZE` | `1000` | Maximum chunk length in characters (> 0) |
| `RAG_CHUNKING__CHUNK_OVERLAP` | `150` | Overlap in characters (>= 0 and < chunk size) |
| `RAG_EMBEDDINGS__PROVIDER` | `hashing` | `hashing` or `openai_compatible` |
| `RAG_EMBEDDINGS__MODEL` | unset | Model name; required for `openai_compatible` |
| `RAG_EMBEDDINGS__DIMENSIONS` | `256` | Vector length; must match the model's output |
| `RAG_EMBEDDINGS__QUERY_PREFIX` | empty | Text put in front of every query (`openai_compatible` only) |
| `RAG_EMBEDDINGS__DOCUMENT_PREFIX` | empty | Text put in front of every document chunk (`openai_compatible` only) |
| `RAG_EMBEDDINGS__BASE_URL` | `https://api.openai.com/v1` | API base URL (`/embeddings` is appended) |
| `RAG_EMBEDDINGS__API_KEY` | unset | Bearer token; leave unset for local servers |
| `RAG_EMBEDDINGS__BATCH_SIZE` | `64` | Texts per request (1 to 2048) |
| `RAG_EMBEDDINGS__TIMEOUT` | `30` | Request timeout in seconds |
| `RAG_EMBEDDINGS__MAX_RETRIES` | `3` | Retries on 429, 5xx and network errors (0 to 10) |
| `RAG_GENERATION__PROVIDER` | `openai_compatible` | Chat model provider |
| `RAG_GENERATION__MODEL` | unset | Chat model name; required by `ask` and by the `/ask` endpoint |
| `RAG_GENERATION__JUDGE_MODEL` | unset | Model that grades answers in `evaluate-answers --judge`, on the same server; the chat model itself when unset |
| `RAG_GENERATION__BASE_URL` | `http://localhost:11434/v1` | API base URL (`/chat/completions` is appended); default is local Ollama |
| `RAG_GENERATION__API_KEY` | unset | Bearer token; leave unset for local servers |
| `RAG_GENERATION__TIMEOUT` | `60` | Request timeout in seconds |
| `RAG_GENERATION__MAX_RETRIES` | `2` | Retries on 429, 5xx and network errors (0 to 10) |
| `RAG_GENERATION__TEMPERATURE` | `0` | Sampling temperature (0 to 2) |
| `RAG_GENERATION__CONTEXT_CHAR_BUDGET` | `6000` | Characters of numbered passages sent per question |
| `RAG_GENERATION__TOP_K` | `5` | Chunks retrieved per question (1 to 50) |
| `RAG_RERANKING__PROVIDER` | `lexical_coverage` | `lexical_coverage` (baseline, not a model) or `http`; the commands' `--reranker` option overrides it |
| `RAG_RERANKING__CANDIDATE_DEPTH` | `20` | Candidates taken from the retriever and reranked (> 0) |
| `RAG_RERANKING__IDENTIFIER_WEIGHT` | `2` | `lexical_coverage`: weight of an exact identifier match; a plain term weighs 1 |
| `RAG_RERANKING__HTTP__MODEL` | unset | `http`: model name sent to the rerank server; required for `--reranker http` |
| `RAG_RERANKING__HTTP__BASE_URL` | `http://localhost:8080/v1` | `http`: API base URL (`/rerank` is appended); the question and every candidate's text are sent there |
| `RAG_RERANKING__HTTP__API_KEY` | unset | `http`: bearer token; leave unset for local servers |
| `RAG_RERANKING__HTTP__TIMEOUT` | `30` | `http`: request timeout in seconds |
| `RAG_RERANKING__HTTP__MAX_RETRIES` | `2` | `http`: retries on 429, 5xx and network errors (0 to 10) |
| `RAG_STORAGE__BACKEND` | `memory` | `memory` (embed the corpus in every process) or `pgvector` (read the collection `index` filled) |
| `RAG_STORAGE__DATABASE_URL` | unset | PostgreSQL connection string; required for `pgvector`, kept secret (it holds a password) |
| `RAG_STORAGE__COLLECTION` | `default` | Collection name (`[a-z][a-z0-9_]*`, at most 40 characters): one per corpus, embedding model and chunking |
| `RAG_STORAGE__POOL_SIZE` | `5` | Most database connections one process opens (1-100); concurrent `serve` requests beyond it wait up to 30 s, then get 503 |
| `RAG_API__MAX_BODY_BYTES` | `65536` | Largest request body `serve` accepts (1024 to 10485760); a larger one gets 413 |

For example, a local Ollama server with `nomic-embed-text` would use
`RAG_EMBEDDINGS__PROVIDER=openai_compatible`, `RAG_EMBEDDINGS__MODEL=nomic-embed-text`,
`RAG_EMBEDDINGS__DIMENSIONS=768` and `RAG_EMBEDDINGS__BASE_URL=http://localhost:11434/v1`. That
model also expects `RAG_EMBEDDINGS__QUERY_PREFIX="search_query: "` and
`RAG_EMBEDDINGS__DOCUMENT_PREFIX="search_document: "`. Quote them in a `.env` file: the space at the
end is part of the prefix, and unquoted values lose it.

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

## Demo without a model server

```powershell
.venv\Scripts\python -m rag_system demo
```

It takes one question of the Driftwood v2 benchmark, shows where each retrieval method ranks its
evidence, and scores two answers. Its settings are fixed, so this is the output everywhere (a test
compares it with this block):

```text
Demo without a model server: the embedder hashes words, the reranker matches terms, and
both answers were written in advance. None of them is a trained model.

Corpus: 11 documents, 93 chunks. Benchmark: 64 judged queries.
Question: How do I fix E3001 after renaming a task?

                             this question           all queries
retrieval                    evidence rank      Recall@5     MRR
dense (token hashing)        not in top 10         0.469   0.349
BM25                                     2         0.750   0.630
hybrid (both, RRF)                       7         0.609   0.502
BM25, reranked                           1         0.727   0.660

Passages sent with the question (BM25, reranked):
  [1] error-codes.md       E3001 is reported when the job names a task that no impor...
  [2] error-codes.md       ## Task errors (E3xxx)
  [3] retries.txt          Errors that should not be retried
  [4] settings-file.html   prefetch: how many jobs a worker claims in one transactio...
  [5] operations.html      Database maintenance

Prepared answer that cites its evidence
  The job names a task that no imported module has registered, which happens when a task
  is renamed while old jobs are still queued [1]. List the former name in the `aliases`
  argument of the task decorator until the queue has drained [1].
  [1] is error-codes.md, characters 2412-2689
  citation precision 1.00, evidence coverage 1.00, invalid markers 0.00

Prepared answer with wrong citations
  Raise driftwood.PermanentError so that the job is not retried [3]. Then restart the
  worker [9].
  [3] is retries.txt, characters 635-902
  [9] names no passage
  citation precision 0.00, evidence coverage 0.00, invalid markers 0.50
```

The question was picked because the methods differ on it; the two columns on the right cover all 64
queries and are the recorded [benchmark](#benchmark-the-driftwood-set) rows. There, reranking raises
MRR and lowers Recall@5. The scores under each answer compare its citations with the judged
evidence: the second answer cites a passage about something else and one that was never sent.

## Answering questions with citations

No live language model has been run in this repository yet: the chat client is tested only
against mocked HTTP (`httpx.MockTransport`), and the end-to-end tests use `ScriptedChatModel`,
which replays canned replies. The commands below show how to point `ask` at a local Ollama
server; their output depends on the model.

```powershell
# Once: ollama pull llama3.1:8b  (any chat model your server has works)
$env:RAG_GENERATION__MODEL = "llama3.1:8b"
.venv\Scripts\python -m rag_system ask benchmarks\driftwood\corpus "What happens to a job when its worker process dies mid-task?"
.venv\Scripts\python -m rag_system ask benchmarks\driftwood\v2\corpus "What does error E2017 mean?" --retriever hybrid --top-k 8
.venv\Scripts\python -m rag_system ask benchmarks\driftwood\v2\corpus "What does error E2017 mean?" --reranker lexical_coverage --rerank-depth 20
.venv\Scripts\python -m rag_system ask benchmarks\driftwood\v2\corpus "What does error E2017 mean?" --filter source=error-codes.md
```

`--filter KEY=VALUE` (repeatable) answers only from matching passages; the keys are those of the HTTP
API's [`filters`](#serving-over-http). `ask` prints the answer, then one line per cited passage (`[n] source  chars start-end  chunk id`,
with `page 3` or `pages 3-4` after the source for a PDF)
and warnings for markers that name no passage, answers without citations, and passages dropped
over the budget. It exits with code 2 and a one-line message when no chat model is configured
or its server cannot be reached, and with code 1 when the server answers with an error.

The pipeline can also be driven from Python. This example runs without a model server because
the reply is scripted; it shows the citation checks, not answer quality:

```python
from pathlib import Path

from rag_system.chunking import build_chunker
from rag_system.config import ChunkingSettings, GenerationSettings
from rag_system.generation import ScriptedChatModel, generate_answer
from rag_system.ingestion import ingest_directory
from rag_system.retrieval import BM25Retriever

corpus = Path("benchmarks/driftwood/corpus")
documents = ingest_directory(corpus).documents
chunker = build_chunker(ChunkingSettings())
retriever = BM25Retriever()
retriever.index([chunk for document in documents for chunk in chunker.chunk(document)])

# A canned reply, NOT a language model.
model = ScriptedChatModel(["The lease expires and the job becomes ready again [1]. [7]"])
answer = generate_answer(
    "What happens to a job when its worker process dies mid-task?",
    retriever,
    model,
    {document.id: document for document in documents},
    GenerationSettings(),
    source_root=corpus,
)
for citation in answer.citations:
    print(citation.number, citation.label, citation.start, citation.end)  # 1 overview.md 0 979
print(answer.invalid_markers, answer.uncited)  # [7] False: only 5 passages were sent
```

## Serving over HTTP

```powershell
.venv\Scripts\python -m rag_system serve benchmarks\driftwood\v2\corpus --strategy markdown --chunk-size 300 --chunk-overlap 50 --port 8000
```

`serve` indexes the corpus once at startup (restart it to pick up changed files; with the
pgvector backend it reuses the stored vectors, see
[Persistent index with pgvector](#persistent-index-with-pgvector)) and takes the same chunking,
retriever and reranker options as `ask`. It has no authentication and listens on 127.0.0.1 unless
`--host` says otherwise. A request body over `RAG_API__MAX_BODY_BYTES` (64 KiB) is refused before it
is read in full; there is no rate limit, so put a reverse proxy in front of anything public.
Without `RAG_GENERATION__MODEL` it is search-only: `/ask` answers 503.
Interactive API documentation is at `/docs`.

| Endpoint | Body | Returns |
| --- | --- | --- |
| `GET /health` | | Document and chunk counts, skipped files, retriever, configured chat model |
| `POST /search` | `query`, `top_k` (1 to 50, default 5), `filters` | Ranked chunks with source, offsets, PDF pages, text and score |
| `POST /ask` | `question`, `top_k` (default `RAG_GENERATION__TOP_K`), `filters` | Answer, resolved citations, invalid markers and the passages shown to the model |
| `GET /metrics` | | Request, stage and answer counts and durations in the Prometheus text format |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/search -Method Post -ContentType application/json -Body '{"query": "What does E2017 mean?", "top_k": 3}'
```

`filters` are exact matches, and all of them must hold. They apply to the document (`source` and
`title` as responses show them, `media_type` such as `text/html`, or `document_id`) or to chunk
metadata (`heading_path` with the markdown chunker):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/search -Method Post -ContentType application/json -Body '{"query": "worker error", "filters": {"source": "error-codes.md"}}'
```

Every error has the same shape:

```json
{"error": {"type": "chat_model_unavailable", "message": "The chat model server could not be reached.", "request_id": "e2e-1", "fields": []}}
```

| Status | `type` |
| --- | --- |
| 413 | `request_too_large`: the body is over `RAG_API__MAX_BODY_BYTES` |
| 422 | `invalid_request` (`fields` names the invalid fields) |
| 502 | `chat_model_error`, `embedding_error`, `reranker_error`: the provider answered, but not usably |
| 503 | `chat_model_not_configured`, `chat_model_unavailable`, `embedding_unavailable`, `reranker_unavailable`, `vector_store_unavailable` |
| 500 | `internal_error`; the traceback is in the log under the same request id |

Each request is logged to stderr as one JSON line with its `X-Request-ID` (the caller's, or a new
one), status, duration and counts. Questions and answers are not logged.

`GET /metrics` counts since the process started:

| Metric | Labels | Meaning |
| --- | --- | --- |
| `rag_http_request_duration_seconds` | `method`, `route`, `status` | Requests: `_count` and `_sum` of their durations |
| `rag_stage_duration_seconds` | `stage` (`retrieval`, `generation`), `outcome` (`ok`, `error`) | Pipeline calls, so a slow answer can be traced to the search or to the model. Retrieval includes reranking |
| `rag_answers_total` | `result` (`cited`, `uncited`, `declined`) | Answers by whether they cite a passage they were given; a growing `uncited` share means unsupported answers |

An average over the last five minutes is `rate(..._sum[5m]) / rate(..._count[5m])`. There are no
histograms, so no percentiles. Label values never come from a request (an unknown path is
`unmatched`), and like the other endpoints `/metrics` has no authentication.

## Persistent index with pgvector

By default every `ask`, `evaluate-answers` and `serve` run embeds the whole corpus in memory. With
the pgvector backend the corpus is embedded once by `index`, and dense and hybrid retrieval read
the stored vectors:

```powershell
docker compose up -d --wait
$env:RAG_STORAGE__BACKEND = "pgvector"
$env:RAG_STORAGE__DATABASE_URL = "postgresql://rag:rag@127.0.0.1:5442/rag"   # compose's local-only credentials
$env:RAG_STORAGE__COLLECTION = "driftwood_v2_md300"
.venv\Scripts\python -m rag_system index benchmarks\driftwood\v2\corpus --strategy markdown --chunk-size 300 --chunk-overlap 50
# collection driftwood_v2_md300: hashing-blake2b-256, markdown 300/50; 11 documents, 93 chunks
# added 93, already stored 0, removed 0
.venv\Scripts\python -m rag_system index benchmarks\driftwood\v2\corpus --strategy markdown --chunk-size 300 --chunk-overlap 50
# added 0, already stored 93, removed 0
.venv\Scripts\python -m rag_system serve benchmarks\driftwood\v2\corpus --retriever hybrid --strategy markdown --chunk-size 300 --chunk-overlap 50

# List the collections (* = RAG_STORAGE__COLLECTION), then drop one; --drop alone only says what it would delete
.venv\Scripts\python -m rag_system collections
.venv\Scripts\python -m rag_system collections --drop driftwood_v2_md300 --yes
```

- `index` embeds only the chunks the collection does not hold (by chunk id) and removes stored
  chunks that are no longer in the corpus, so a re-run after a change embeds only what changed.
  Work is stored in batches of 256 chunks; an interrupted run keeps them.
- A collection records its embedding model (with its prefixes, if any), dimension and chunking. Opening it with other
  settings (in `index`, `ask` or `serve`) exits with code 2 instead of mixing chunks; use another
  `RAG_STORAGE__COLLECTION` for other settings.
- `ask`, `evaluate-answers` and `serve` still read and chunk the corpus files (for citations and
  BM25), but embed no chunk. If the files changed since `index`, they exit with code 2 and ask for
  `index` to be run again. An unreachable database is also exit code 2, and a 503
  (`vector_store_unavailable`) once `serve` is running.
- BM25 stays in memory, rebuilt from the chunks at start; `--retriever bm25` never opens the
  database. `evaluate` always uses the exact in-memory store (recorded benchmark rows stay
  comparable) and says so when the backend is `pgvector`.
- Chunk ids hash the absolute source path, so a corpus moved to another folder is indexed again.
- `collections` lists each collection with its chunk count, embedding model and chunking.
  `collections --drop NAME --yes` deletes its table and registration in one transaction; without
  `--yes` it prints what it would delete and exits with code 2. To change the settings of a
  collection, drop it and run `index` again, or use another name.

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

With that one query the example prints:

```text
dense:hashing-blake2b-512: 1 queries
  recall@1       0.000
  recall@3       1.000
  recall@5       1.000
  precision@1    0.000
  precision@3    0.333
  precision@5    0.200
  ndcg@1         0.000
  ndcg@3         0.631
  ndcg@5         0.631
  mrr            0.500
```

## Evaluating answers

```powershell
$env:RAG_GENERATION__MODEL = "llama3.1:8b"
.venv\Scripts\python -m rag_system evaluate-answers benchmarks\driftwood\v2\corpus benchmarks\driftwood\v2\queries.jsonl --output answers.json
```

The command asks every query once, takes the same chunking, retriever, reranker and context options
as `ask`, and prints three columns: all queries, queries whose evidence was in the context, and
queries whose evidence was missing from it (a retrieval miss, where declining is the right answer).

| Score | Meaning |
| --- | --- |
| `citation_precision` | Cited passages that contain judged evidence / cited passages |
| `evidence_coverage` | Judged passages inside cited passages / judged passages |
| `context_coverage` | Judged passages sent to the model / judged passages; the ceiling for coverage |
| `invalid_marker_share` | Cited numbers that name no passage / cited numbers |

These scores say whether an answer cites the right passages, not whether its wording is correct.
A mean covers only the answers a score is defined for, so read it with the `cited`, `uncited` and
`declined` counts. A query whose request fails is listed and the run goes on (exit code 1). Three
failed requests in a row end it, as does a lost vector store, embedding or rerank server; what was
scored until then is still printed and written, marked `PARTIAL` (exit code 1, or 2 when nothing had
been scored because the chat server or the database could not be reached). Ctrl+C does the same and
exits with 130; the question in progress is left out.

### Groundedness and relevance

`--judge` sends each answer that is not declined to a second request, with the passages the answer was
written from. The model named by `RAG_GENERATION__JUDGE_MODEL` (default: the chat model itself) says for
every sentence whether the passages support it, and whether the answer addresses the question.

| Score | Meaning |
| --- | --- |
| `groundedness` | Mean share of an answer's sentences that the judge found supported |
| `relevance` | Share of the judged answers that address the question |
| `judged`, `unjudged` | Answers with a usable verdict, and answers whose request or reply failed |

A sentence with citations is checked against the passages it cites, one without against all of them.
An unusable verdict is listed as `UNJUDGED`, left out of the means and makes the command exit with 1;
three failed judge requests in a row end the run like a lost chat server. The report keeps the verdict
and reason for every sentence.

These are one model's opinions: they change with the judge, a model grading its own answers tends to be
lenient, and compare two reports only when `judge_model` is the same. No real model has judged anything
in this repository yet; the tests use scripted verdicts. See `docs/adr/0018-judged-answers.md`.

### Stopped runs

A partial report written with `--output` can be finished later instead of started again:

```bash
python -m rag_system evaluate-answers benchmarks/driftwood/corpus benchmarks/driftwood/queries.jsonl \
    --resume report.json --output report.json
```

Its answers are kept and only the rest of the dataset is asked; failed answers at its end, usually
what stopped it, are asked again. The corpus and dataset content, chunking, retrieval, reranking,
embedding, model, judge and generation settings must all be the same, or the command refuses (exit code 2)
before any question is asked. The finished report says how many queries it took from the earlier run.

The report also records what it was measured on: content fingerprints of the corpus and the dataset
(the same ones as in the retrieval records), chunking, retrieval, reranking and embedding settings.
`AnswerReport.comparable_with` uses them: two reports are comparable when both runs are complete and
used the same corpus and dataset. See `docs/adr/0015-answer-report-provenance.md`. There are no
results to show yet: no live model has been run in this repository.

## Benchmark: the Driftwood set

Two versions, each with its own corpus, queries and results file. v2 was added beside v1 rather
than editing it, so the v1 rows stay comparable and replayable (ADR 0006). Record new runs on
v2.

Run one configuration and record it:

```powershell
.venv\Scripts\python -m rag_system evaluate benchmarks/driftwood/v2/corpus benchmarks/driftwood/v2/queries.jsonl --strategy markdown --chunk-size 300 --chunk-overlap 50 --retriever bm25 --output benchmarks/driftwood/v2/results.jsonl
```

Add `--reranker lexical_coverage` (and optionally `--rerank-depth N`) to rerank the retriever's
candidates before scoring.

### v2

Recorded in `benchmarks/driftwood/v2/results.jsonl` (11 documents, 64 queries: the 31 v1
queries, 20 that name an exact identifier such as `E1042`, `--max-jobs` or
`wal_autocheckpoint`, and 13 paraphrased so that they share no word with their evidence apart
from function words). Same retriever settings as v1 below:

| Retriever | Chunking | Size / overlap | Chunks | Recall@1 | Recall@5 | Recall@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| dense | markdown | 300 / 50 | 93 | 0.227 | 0.469 | 0.531 | 0.358 | 0.349 |
| bm25 | markdown | 300 / 50 | 93 | 0.477 | 0.750 | 0.797 | 0.624 | 0.630 |
| hybrid | markdown | 300 / 50 | 93 | 0.359 | 0.609 | 0.695 | 0.508 | 0.502 |
| dense | recursive | 1000 / 150 | 27 | 0.211 | 0.578 | 0.789 | 0.431 | 0.375 |
| bm25 | recursive | 1000 / 150 | 27 | 0.508 | 0.828 | 0.875 | 0.672 | 0.671 |
| hybrid | recursive | 1000 / 150 | 27 | 0.391 | 0.773 | 0.875 | 0.591 | 0.562 |

By group on markdown 300/50 (Recall@5): BM25 finds all 20 identifier passages (dense 0.675),
and every method is near the floor on the 13 paraphrased queries (dense 0.077, BM25 0.231).
The only embedder available for these runs is the token-hashing baseline, so "dense" is a
lexical baseline without idf, not a semantic retriever; the paraphrased group is there for the
first semantic-embedder run. ADR 0006 has the per-group table.

#### Reranking (lexical baseline)

The same BM25 and hybrid runs with their top 20 candidates reranked by `lexical_coverage`
(identifier weight 2), recorded 2026-12-14 in the same file. This reranker is a deterministic
term-matching heuristic, not a neural or cross-encoder model. The settings are its defaults,
chosen before the runs; each configuration was run once and nothing was tuned afterwards. The
rows without a reranker are repeated from the table above:

| Retriever | Reranker | Chunking | Size / overlap | Recall@1 | Recall@5 | Recall@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| bm25 | none | markdown | 300 / 50 | 0.477 | 0.750 | 0.797 | 0.624 | 0.630 |
| bm25 | lexical_coverage, depth 20 | markdown | 300 / 50 | 0.531 | 0.727 | 0.797 | 0.644 | 0.660 |
| hybrid | none | markdown | 300 / 50 | 0.359 | 0.609 | 0.695 | 0.508 | 0.502 |
| hybrid | lexical_coverage, depth 20 | markdown | 300 / 50 | 0.531 | 0.695 | 0.727 | 0.610 | 0.635 |
| bm25 | none | recursive | 1000 / 150 | 0.508 | 0.828 | 0.875 | 0.672 | 0.671 |
| bm25 | lexical_coverage, depth 20 | recursive | 1000 / 150 | 0.539 | 0.805 | 0.906 | 0.683 | 0.686 |
| hybrid | none | recursive | 1000 / 150 | 0.391 | 0.773 | 0.875 | 0.591 | 0.562 |
| hybrid | lexical_coverage, depth 20 | recursive | 1000 / 150 | 0.492 | 0.789 | 0.891 | 0.656 | 0.652 |

How to read it:

- Over BM25 the result is mixed and small. Recall@1 rises by 0.055 and 0.031 and MRR by 0.030
  and 0.015, while Recall@5 falls by 0.023 on both chunkings (one query moves a mean by 0.016,
  so these are one to four queries' worth). Per query, on markdown 300/50 MRR improves for 9
  queries and gets worse for 4; on recursive 1000/150 it improves for 11 and gets worse for 7.
  That is not a clear win. Recall@10 can only change because 20 candidates are reranked, not
  10: it is unchanged on markdown and two queries better on recursive.
- The gain is all in the 20 identifier queries, where the exact-match weight does what it was
  built for: MRR 0.768 to 0.900 on markdown 300/50 and 0.765 to 0.900 on recursive 1000/150.
- It hurts the 31 natural-language v1 queries: MRR 0.739 to 0.715 and Recall@5 0.806 to 0.758
  on markdown 300/50; MRR 0.824 to 0.753 and Recall@1 0.645 to 0.548 on recursive 1000/150.
  Coverage has no idf, so common words count as much as rare ones. For "How do I create the
  database tables for the first time?" on recursive 1000/150, a chunk matching `database`,
  `first`, `for`, `how`, `the`, `time` (6 of 10 terms) passes the evidence chunk, which BM25 had
  first and which matches `create`, `database`, `tables`, `the` (4 of 10).
- Over hybrid the gain is larger (MRR 0.502 to 0.635 and 0.562 to 0.652), but hybrid here fuses
  BM25 with the token-hashing baseline, so the reranker is mostly undoing the noise that fusion
  added. Reranked hybrid is at or below reranked BM25 on every metric in the table, and its MRR
  about matches (markdown) or trails (recursive) BM25 without a reranker.
- The 13 paraphrased queries stay near the floor (Recall@5 0.154 or 0.231 in every row, one
  query lower after reranking on recursive 1000/150); a term matcher cannot help there by
  construction.

`compare` shows the queries behind such means, from the recorded rows and without running anything
again. Without row numbers it lists the rows of the file; `--group PREFIX` splits by query id:

```powershell
.venv\Scripts\python -m rag_system compare benchmarks/driftwood/v2/results.jsonl 2 7 --group id- --group para-
```

```text
baseline   row 2: bm25:k1=1.2,b=0.75 markdown size=300 overlap=50
candidate  row 7: rerank:lexical-coverage:idw=2,depth=20[bm25:k1=1.2,b=0.75] markdown size=300 overlap=50
rank of the first relevant chunk in the top 10

queries      count  better  worse  same  sign test p              MRR
all             64       9      4    51        0.267   0.630 -> 0.660
id-             20       6      0    14        0.031   0.768 -> 0.900
para-           13       1      2    10        1.000   0.157 -> 0.159
other           31       2      2    27        1.000   0.739 -> 0.715

better
  db-location          3 -> 2
  lease-length         4 -> 3
  id-e2017             3 -> 1
  id-e3001             2 -> 1
  id-e1093             3 -> 2
  id-max-jobs          5 -> 2
  id-synchronous-full  2 -> 1
  id-purge-dry-run     2 -> 1
  para-preflight       4 -> 3

worse
  worker-dies        3 -> 6
  windows-onedrive   1 -> 6
  para-lost-claim    8 -> 9
  para-batch-claims  6 -> 8
```

A sign test asks how often a split this uneven would come up if a changed query were equally likely
to gain or lose. For all queries that is 27% of the time, so the higher mean MRR is no evidence of a
general improvement. The 6 to 0 split of the identifier queries is stronger, but it is one of four rows
looked at here, and the queries were written for this project.

So on this benchmark the lexical baseline is useful for identifier lookups and not as a general
second stage. It is kept as the reference a model-backed reranker has to beat, measured on the
same rows. ADR 0008 has the per-group table.

### v1

Recorded in `benchmarks/driftwood/results.jsonl` (7 documents, 31 queries). Dense is the
hashing embedder (256 dimensions) with exact in-memory search; BM25 uses k1 = 1.2, b = 0.75;
hybrid is reciprocal rank fusion of those two (k = 60, 50 candidates each):

| Retriever | Chunking | Size / overlap | Chunks | Recall@1 | Recall@5 | Recall@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| dense | recursive | 1000 / 150 | 13 | 0.242 | 0.774 | 0.952 | 0.539 | 0.486 |
| bm25 | recursive | 1000 / 150 | 13 | 0.742 | 1.000 | 1.000 | 0.844 | 0.882 |
| hybrid | recursive | 1000 / 150 | 13 | 0.613 | 1.000 | 1.000 | 0.763 | 0.787 |
| dense | recursive | 300 / 50 | 43 | 0.210 | 0.548 | 0.726 | 0.425 | 0.398 |
| dense | fixed | 300 / 50 | 41 | 0.274 | 0.565 | 0.742 | 0.434 | 0.403 |
| dense | markdown | 300 / 50 | 46 | 0.274 | 0.581 | 0.742 | 0.468 | 0.451 |
| bm25 | markdown | 300 / 50 | 46 | 0.581 | 0.839 | 0.903 | 0.722 | 0.756 |
| hybrid | markdown | 300 / 50 | 46 | 0.371 | 0.726 | 0.823 | 0.586 | 0.586 |

How to read it: on markdown 300/50, BM25 beats the hashing dense baseline by about 0.3 in
Recall@1 and MRR, roughly ten queries' worth, so it is not noise even on 31 queries (one query
moves a mean by 1/31 = 0.032). Hybrid lands between the two: the hashing embedder matches
tokens without idf weighting, so fusing it with equal weight pulls BM25's ranking down; with a
semantic embedder the result may differ, and that run has not been made. The 1000-character
rows score higher partly because the corpus is only 13 chunks at that size (ten results cover
most of it); compare runs with similar chunk counts.

## Planned (not implemented yet)

An approximate HNSW index for the pgvector store (measured against exact search), pgvector for
`evaluate`, a recorded run of a reranking model (measured against the
lexical baseline), streaming and token-aware context
budgets for generation, ingestion over HTTP and Docker packaging.

## Layout

```
src/rag_system/
  config.py        settings
  models.py        Document, Chunk
  ingestion/       loaders, registry, normalization, file and directory ingest
  chunking/        Chunker protocol, strategies, factory
  embeddings/      Embedder protocol, hashing and OpenAI-compatible providers, factory
  storage/         VectorStore protocol, exact in-memory store, pgvector store, build_store
  retrieval/       Retriever protocol, dense, BM25 and hybrid (RRF) retrievers
  reranking/       Reranker protocol, lexical-coverage baseline, HTTP rerank client,
                   RerankingRetriever, factory
  evaluation/      metrics, JSONL datasets, retrieval evaluation report, experiment records,
                   answer scoring
  generation/      ChatModel protocol, OpenAI-compatible chat client, scripted test double,
                   context assembly, prompt, citation parsing, generate_answer
  corpus_index.py  a corpus folder ingested, chunked and indexed in one step; index_corpus fills
                   a persistent collection once
  api/             FastAPI app, request/response schemas, error mapping, request middleware, metrics
  observability.py JSON log formatter and request id
  demo.py          the demo command: retrieval, citations and scoring with prepared answers
  cli.py           argparse CLI
tests/             pytest suite and fixtures
benchmarks/        committed evaluation corpora, datasets and recorded results
docs/architecture.md  the pipeline in two diagrams, and what each module uses
docs/modules.md    what each module does, in detail
docs/adr/          architecture decision records
```

[docs/architecture.md](docs/architecture.md) shows how the parts fit together, [docs/modules.md](docs/modules.md)
says what each one does, and [docs/adr/](docs/adr/) holds the 18 decision records.
