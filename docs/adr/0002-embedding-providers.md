# ADR 0002: Embedding providers

- Status: accepted
- Date: 2026-12-04

## Context

Chunks need vectors before they can be stored and searched. The embedding model must be
swappable (hosted API, local server, later a local library), tests must run without a
network or a model download, and storage needs to know the vector length up front
(a pgvector column has a fixed dimension).

## Decision

### One synchronous `Embedder` protocol

```python
class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...
    @property
    def dimensions(self) -> int: ...
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
```

`embed_documents` returns one vector per input, in input order, each of length
`dimensions`. Empty or whitespace-only texts are rejected with `EmbeddingInputError`
(hosted APIs reject them too, and chunks are never empty). Documents and queries have
separate methods so that providers needing different treatment (query prefixes,
asymmetric models) can add it without changing callers.

The protocol is synchronous because every current caller is synchronous: the CLI and
the ingestion and chunking pipeline run as a batch job, and an indexing run sends
batches one after another anyway. An async protocol would force an event loop into the
CLI and the tests for no gain today. When the FastAPI layer arrives, query embedding is
one short call per request and can run in FastAPI's thread pool; if profiling shows
that is not enough, an `AsyncEmbedder` protocol (backed by `httpx.AsyncClient`) can be
added next to this one without changing it.

`dimensions` is configured, not discovered from the first response, so a mismatch
between the configured model and the storage schema fails on the first batch instead
of after vectors of the wrong size have been written.

### Providers

- `HashingEmbedder` (`provider=hashing`, the default): signed feature hashing of
  NFKC-normalized, casefolded word tokens into an L2-normalized vector. It uses BLAKE2b,
  not Python's salted `hash()`, so vectors are identical across processes and machines.
  It is a deterministic baseline and test embedder, not a semantic model: texts are
  close only when they share words. Text with no word tokens maps to the zero vector.
- `OpenAICompatibleEmbedder` (`provider=openai_compatible`): `POST {base_url}/embeddings`
  with `{"model": ..., "input": [...]}`. This request shape is served by OpenAI and by
  local servers such as Ollama, vLLM and LM Studio, so one client covers hosted and
  local models. It uses `httpx` directly instead of a vendor SDK to keep the dependency
  small and the behaviour (retries, validation) under our control.

### HTTP client behaviour

- Inputs are sent in batches of `batch_size`; results are sorted by the response's
  `index` field and must cover `0..n-1` exactly once.
- Responses are validated: JSON shape, count, finite numbers, and every vector's length
  equals `dimensions`. Failures raise `EmbeddingResponseError`.
- 429, 5xx and transport errors (connection failures, timeouts) are retried up to
  `max_retries` times with exponential backoff (0.5 s, 1 s, 2 s, ...), or the server's
  numeric `Retry-After`, capped at 30 s. Other 4xx statuses fail immediately. Final
  failures raise `EmbeddingProviderError` with `status_code` (or `None` when no response
  was received). The sleep function is injectable so tests do not wait.
- The API key is optional (local servers need none), held as `SecretStr` in settings,
  and only placed in the `Authorization` header. Log lines and error messages contain
  the URL, status and the provider's error message, never request headers.

### Configuration

An `embeddings` settings group (`RAG_EMBEDDINGS__*`) selects the provider and its
options; `build_embedder(settings.embeddings)` returns the configured `Embedder`. The
default is the hashing embedder so that the project runs with no external service.

## Consequences

- Adding a provider means one class satisfying the protocol plus one factory branch.
- Callers that build an HTTP embedder own its connection pool and should close it
  (`close()` or `with`); the protocol does not include `close()` because the hashing
  embedder holds no resources.
- Vectors are plain `list[float]`; no NumPy dependency. This is adequate for the batch
  sizes involved and can be revisited when retrieval needs vector math in Python.
- Not handled yet: token-length limits per input (texts that are too long fail with the
  provider's 400 error), request-size limits other than the batch count, and the OpenAI `dimensions` request parameter for shortened
  embeddings.

## Addendum (2026-12-23): query and document prefixes

Models such as nomic-embed-text and e5 are trained with a short text in front of each input that says
whether it is a query or a document. Without it their ranking gets worse, with no error to show for
it, so the first run of a semantic embedder would have been measured unfairly.

- `RAG_EMBEDDINGS__QUERY_PREFIX` and `RAG_EMBEDDINGS__DOCUMENT_PREFIX` (default empty) are put in
  front of the text sent to the provider. Chunk text, ids, offsets and citations do not change.
- The prefixes are explicit settings, not guessed from the model name: servers name the same model
  differently, and a wrong guess would be silent.
- They are part of `model_name` when set, for example
  `nomic-embed-text[query='search_query: ',document='search_document: ']`. Stores, pgvector
  collections, experiment records and answer reports already compare or record that name, so vectors
  made with other prefixes are refused everywhere without a schema change. Existing collections and
  records keep their names.
- The query prefix is in the name although it does not change stored vectors. A collection indexed
  with both prefixes and queried without the query prefix is the likeliest mistake, and it should be
  refused. The cost: changing only the query prefix means indexing again.
- The hashing embedder ignores them, as it ignores the other HTTP settings.
- Checked with mocked HTTP only; no model has run with them yet.
