# ADR 0014: A model-backed reranker over HTTP

- Status: accepted
- Date: 2026-12-18

## Context

ADR 0008 added the reranking stage with a lexical baseline and left room for a model. A
cross-encoder in the process would bring a deep-learning runtime and model downloads into the
package. Rerank servers exist and mostly agree on one request shape, so a small HTTP client covers
local and hosted models, like the embedding (ADR 0002) and chat (ADR 0007) clients do.

## Decisions

1. **`POST {base_url}/rerank` with `model`, `query`, `documents`, `top_n`**, answered by `results`
   with `index` and `relevance_score`. This is the shape Jina, Cohere, vLLM and llama.cpp's server
   document. Hugging Face TEI differs (`texts`, a bare list) and is not supported. The default
   address is a local server, so passages go to a hosted service only when that is configured.
2. **All candidates are scored, or the call fails.** `top_n` is the number of candidates, and a
   response that misses, repeats or invents an index is a `RerankResponseError`. A shorter ranking
   accepted silently would look like worse retrieval in an evaluation. The cut to `top_k` and the
   tie order (first-stage order) stay in this package.
3. **No fallback to the first-stage order.** A failed reranker ends `evaluate` without a record, and
   `ask` or `/search` with an error. Falling back would mix reranked and unreranked results under
   one retriever name.
4. **Typed errors as in the other clients.** `RerankProviderError` (no status code means
   unreachable) and `RerankResponseError`. The CLI prints one line and exits 1; the API answers 503
   `reranker_unavailable` or 502 `reranker_error` without upstream details.
5. **The server settings stay out of experiment records.** They are a separate group
   (`RAG_RERANKING__HTTP__*`) that is excluded from dumps, so a committed `results.jsonl` cannot
   contain an internal address. The model name is kept in the record's `retriever`
   (`rerank:http:<model>,depth=20[...]`). The record schema stays at 3: lexical rows are unchanged.
   Because the group is missing from a loaded record, the rule that `http` needs a model name is
   checked when the reranker is built, not by the settings model.
6. **One retry loop.** The embedding and chat clients had the same loop twice. A third copy was the
   point to move it to `_http.RetryingPost`; messages and behaviour of the two clients are unchanged.

## Consequences

- The client is tested with a mocked transport, and the commands with a localhost server that counts
  words. No reranking model has run, so no benchmark row was recorded and nothing is claimed about
  quality. The reference rows are those of ADR 0008.
- Long candidates can exceed a model's input limit; whether the server truncates or refuses them is
  up to the server.
