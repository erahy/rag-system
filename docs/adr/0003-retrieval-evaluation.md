# ADR 0003: Vector store contract, baseline retrieval and how retrieval is evaluated

- Status: accepted
- Date: 2026-12-07

## Context

The roadmap puts pgvector storage before retrieval, and retrieval before evaluation. pgvector
needs Docker, which was not available in this session. More importantly, hybrid retrieval and
reranking must be measured against a baseline, so the measuring tools have to exist before those
features do. This step therefore builds the storage contract, an exact in-memory store, the
dense baseline retriever and the evaluation metrics; pgvector implements the same contract next.

## Decisions

### 1. A small `VectorStore` protocol, bound to one embedding model

`add(chunks, vectors)` upserts by chunk id; `search(query, k, where)` returns at most `k`
`SearchHit(chunk, score)` best first, ties broken by chunk id. A store knows its `model_name`
and `dimensions` and refuses other vectors (`EmbeddingMismatchError`), and `DenseRetriever`
refuses an embedder that does not match its store. Mixing models in one index produces scores
that look valid and mean nothing, so it is an error, not a warning. The pgvector schema will
record the model name for the same reason.

Metadata filters are exact-match on chunk metadata, plus a reserved `document_id` key.
Document-level fields (source, media type, title) are not on chunks; filtering on them waits for
the pgvector schema, which has a documents table.

### 2. Exact in-memory search, on purpose

`InMemoryVectorStore` compares the query with every vector (pure Python, cosine on normalized
vectors). It is not a toy stand-in: exact search is the reference an approximate index (pgvector
HNSW/IVFFlat) is checked against, and it keeps tests free of external services. Its cost,
O(chunks x dimensions) per query, is stated in its docstring and README.

### 3. Relevance is judged by evidence passages, not chunk ids

Chunk ids depend on the absolute source path and the chunking settings, so a dataset keyed by
chunk id would break on another machine and could not compare chunkers. Each query instead lists
short evidence passages copied from the corpus, each graded 1-3; a chunk is relevant to a passage
if its text contains the passage after NFKC, casefolding and whitespace collapsing. The known
cost: a passage split across two chunks is found in neither, so passages must be shorter than
the smallest chunk size under test.

### 4. Metric definitions

Over the first `k` results: Recall@k is the share of passages contained in at least one result;
Precision@k is the share of the `k` positions holding a relevant result (missing positions count
as not relevant); MRR is `1/rank` of the first relevant result over the retrieved depth;
nDCG@k uses gain = grade and a `log2(rank + 1)` discount, credits each passage once (at the first
result containing it) and each result with at most one passage. That last rule stops overlapping
chunks that repeat a passage from inflating the score, and keeps nDCG <= 1.

`evaluate_retrieval` retrieves `max(k)` results once per query and scores every cut-off from that
list, so metrics at different `k` are consistent with each other.

## Consequences

- The first measured baseline (hashing embedder, 200-character recursive chunks, fixture corpus)
  is pinned in a test. It already shows a real miss: a Markdown heading lands in the previous
  chunk and that chunk outranks the evidence. That is the kind of difference chunking and hybrid
  experiments must show in numbers.
- Experiment tracking (dataset hash, retriever and chunker config, metrics, timestamp written to
  a results file) is not built yet.
