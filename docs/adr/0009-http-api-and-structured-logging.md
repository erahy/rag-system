# ADR 0009: HTTP API and structured request logging

- Status: accepted
- Date: 2026-12-15

## Context

Until now the pipeline could only be used from Python or through one-shot CLI commands that
re-index the corpus on every call. Roadmap step 12 asks for a service with observability. There
is no persistent store yet (pgvector is blocked), so the index lives in memory.

## Decisions

### 1. The app gets a finished index; `serve` builds it

`create_app(index, chat_model=..., generation=...)` does no ingestion and creates no clients.
`python -m rag_system serve <corpus>` builds the index first, so a bad corpus, bad settings or an
unreachable embedding server is a one-line message and an exit code, not a traceback from a
startup hook. Tests pass a scripted chat model straight to the factory. `build_corpus_index` is
shared with `ask`, so both commands index the same way and take the same options.

There is no `/ingest` endpoint. Adding documents to a process-local index would be lost on
restart and would need locking around retrievers that are otherwise read-only; it belongs with the
persistent store.

### 2. Search-only is a valid configuration

Without `RAG_GENERATION__MODEL` the service starts, warns, and `/ask` answers 503
`chat_model_not_configured`. `/health` reports the configured model name but does not contact its
server: a health check that depends on another service would restart this one for someone else's
outage.

### 3. One error envelope, and provider details stay in the log

Every error, including 404, 405 and validation errors, is
`{"error": {"type", "message", "request_id", "fields"}}`, mapped in `api/errors.py` only. An
unreachable provider is 503 (try again later); a provider that answered badly is 502. Provider
exceptions quote internal URLs and upstream bodies, so their text is logged and the client gets a
fixed message. Documents are named by their path relative to the corpus, never the absolute path.

### 4. Synchronous endpoints

Retrieval and the model clients are synchronous (ADRs 0002, 0007), so endpoints are plain
functions and FastAPI runs them in its thread pool. The index is never changed after it is built.
A slow chat model therefore occupies one of the pool's threads (40 by default) per question.

### 5. One JSON line per request

A small ASGI middleware takes `X-Request-ID` from the caller (only 1 to 64 letters, digits, `.`,
`_` or `-`) or creates one, returns it, and logs method, path, status, duration and fields the
endpoint adds (hits, citations, invalid markers, declined). The id is held in a context variable,
which follows the request into its worker thread, so retry warnings from the model clients carry
it too. Questions, answers and query strings are not logged. The formatter is about 20 lines of
standard library code; no logging dependency was added.

The middleware also answers unhandled exceptions. Starlette's own handler sits outside all user
middleware, so its 500 would have neither the request id nor a log line with a status.

## Consequences

- The corpus is indexed on every start and changes need a restart.
- There is no authentication, rate limit or body-size limit; `serve` binds to 127.0.0.1 unless
  told otherwise, and anything public needs a reverse proxy in front.
- FastAPI and uvicorn are runtime dependencies even for CLI-only use. `httpx2` is a development
  dependency because Starlette's test client has deprecated `httpx`.
- `/ask` has been exercised with the scripted model and mocked HTTP only, not a live model.

## Addendum (2026-12-22): request body limit

The consequences above list "no body-size limit". FastAPI reads a whole body into memory before it
validates it, so one large request could exhaust the process however short the allowed question is.

- `BodyLimitMiddleware` answers 413 `request_too_large` above `RAG_API__MAX_BODY_BYTES` (default 64 KiB;
  a 2000-character question takes at most 24 KB even when fully JSON-escaped). A `Content-Length` over
  the limit is refused without reading the body; other bodies are counted as they arrive, because a
  chunked request declares no length.
- The middleware holds the body and passes it on once it is complete. Raising an error from inside the
  endpoint's `receive` was rejected: FastAPI turns exceptions it meets there into its own 400.
- It runs inside `RequestContextMiddleware`, so a refused request has a request id and a log line. The
  response closes the connection, since the rest of the body is never read.
- Authentication and rate limits are still out of scope.

## Addendum (2026-12-29): metrics

The log has one line per request, but answering "how slow is retrieval compared with the model" or "how
many answers cite nothing" from it needs a log pipeline. `GET /metrics` gives those numbers directly, in
the Prometheus text format.

- Written here instead of adding `prometheus-client`. Two summaries (count and sum) and one counter need a
  dictionary, a lock and a few lines of text formatting. The library would be the right choice as soon as
  histograms or several worker processes are needed; `serve` runs one process.
- Averages only. Percentiles need histogram buckets, and good bucket limits need real latencies: no chat
  model has run behind `/ask` yet.
- Label values come from fixed sets. Unknown paths and methods are folded into `unmatched` and `other`,
  because a label per requested URL would let any client grow the process's memory. For the same reason, and
  for privacy, no question, filter, document or model name is a label.
- The route is looked up from the path, not taken from the router, so a body refused with 413 before
  routing still counts under its endpoint. That works while no route has path parameters.
- Stages are measured by wrapping the retriever and the chat model in `create_app`. The pipeline does not
  know about metrics, and `ask` and `evaluate-answers` are unchanged.
- Counts belong to one app object and start at zero with it, which Prometheus' `rate` expects.
