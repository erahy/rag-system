# ADR 0005: BM25 keyword retrieval and reciprocal rank fusion

- Status: accepted
- Date: 2026-12-09

## Context

Roadmap step 7 is hybrid retrieval, measured against the recorded dense baseline (ADR 0004).
That needs a keyword retriever and a way to combine two rankings, both behind the existing
`Retriever` protocol so the evaluation and experiment code stay unchanged.

## Decisions

### 1. Okapi BM25 in memory, with the Lucene idf

`BM25Retriever` keeps an inverted index (term -> chunk -> count) and scores with k1 = 1.2,
b = 0.75 (both configurable) and `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`. The classic
Robertson idf turns negative for terms in more than half the chunks, which lets a common word
lower a chunk's score; this variant is always positive, so a chunk scores above zero exactly when
it shares a term with the query. Chunks with no shared term are not returned: their score says
nothing about rank, and padding the list with them would hide that the query matched little.
Collection statistics cover the whole index; a filter selects which chunks are returned, not how
they are scored. A repeated query term counts once. Ties are broken by chunk id, as in the vector
store. Persistent keyword search (PostgreSQL full text) can implement the same protocol later.

### 2. A small tokenizer of its own

NFKC, casefold, then runs of letters and digits; no stemming and no stop words. The corpus is
technical documentation, where exact tokens matter (`E1042`, `v2`, option names), and a stemmer
would add a dependency and conflate identifiers. Underscores split (`max_retries` -> `max`,
`retries`), so a question that says "max retries" matches the option. The cost is that inflected
forms do not match ("finds" and "find" differ). The tokenizer is not shared with the hashing
embedder so that changing one does not move the other's recorded baselines.

### 3. Reciprocal rank fusion, not score mixing

`HybridRetriever` sums `1 / (rrf_k + rank)` over the retrievers that returned a chunk (rrf_k = 60,
ranks from 1). Cosine similarities and BM25 scores are on different, query-dependent scales;
mixing them needs normalization and a tuned weight, and on a 31-query set any tuned weight would
be fitted to the test queries. RRF uses only ranks and has one conventional constant. Each
retriever returns `max(k, candidate_depth)` results (default 50) with the same filter, so a chunk
ranked lower by one retriever can still be lifted by the other. Fused ties are broken by chunk id.

### 4. The retriever is part of the experiment record

`ExperimentRecord.retrieval` stores the method and its parameters (BM25 k1 and b; fusion rrf_k
and candidate depth); `embedding` is empty for BM25 runs. Records written before this field
(schema 1) load as dense runs, which they were. The replay test re-runs every recorded method.

## Consequences

- On the Driftwood set (markdown 300/50) BM25 is well ahead of the hashing dense baseline, and
  equal-weight fusion with that baseline scores between the two. The hashing embedder is a token
  matcher without idf, so it adds little that BM25 lacks; whether fusion helps with a semantic
  embedder is still to be measured.
- With 46 chunks and 50 candidates, the dense side contributes its full ranking; on larger
  corpora candidate depth becomes a real recall/latency trade-off.
- BM25 is pure Python and in memory; it suits evaluation and small corpora.
