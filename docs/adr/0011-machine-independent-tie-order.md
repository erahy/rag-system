# ADR 0011: Score ties ordered by chunk content, not chunk id

- Status: accepted
- Date: 2026-12-17
- Amends: ADR 0003 (tie order), ADR 0005 (BM25 and fused ties); re-records four rows of ADR 0004,
  0006 and 0008

## Context

The first CI run on Linux (2026-12-17) failed the test that replays every recorded benchmark row:
two rows of each Driftwood version gave different metrics than on the Windows machine that recorded
them. Running the same rows from a copy of the benchmark in another folder on that machine failed the
same way, so the cause was the checkout path, not the operating system or the Python version.

Every retriever ordered tied scores by chunk id. Chunk ids hash the document id, which hashes the
absolute source path (ADR 0001), so the order of tied chunks changed with the folder. Ties are
common: reciprocal rank fusion gives the same score to rank 1 + rank 3 and rank 3 + rank 1, and the
hashing embedder gives many chunks the same cosine. ADR 0003 had already kept chunk ids out of the
judged dataset for this reason; the tie order had been missed.

## Decision

`rag_system.storage.ranking_key` orders hits by score (best first), then chunk text, then start
offset, then chunk id. The in-memory store, BM25 and hybrid retrieval all use it.

- Text and offset are the same on every machine and in every folder, and they do not depend on the
  order in which chunks were indexed, which a later pgvector store could not promise.
- Insertion order was considered and rejected for that reason: it ties results to the ingest order,
  and existing tests require results that do not depend on index order.
- Only chunks with identical text and offset still fall back to the id. Relevance is judged by
  evidence passages contained in the chunk text (ADR 0003), so such chunks are equally relevant and
  their order cannot change a metric.
- Ordering ties by text is arbitrary in meaning; it is a reproducibility rule, not a relevance
  signal.

Ids still hash the absolute path; changing that would change every id and the `source` field the
API and citations show, for no gain in ranking.

## Re-recorded rows

The four rows whose metrics changed were re-run and replaced in place (`recorded_at` updated, schema
version and settings unchanged). All other rows replay unchanged.

| Benchmark | Retriever | Chunking | Recall@1 | Recall@5 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|
| v1 | hybrid | recursive 1000/150 | 0.645 -> 0.613 | 1.000 -> 1.000 | 0.778 -> 0.763 | 0.809 -> 0.787 |
| v1 | hybrid | markdown 300/50 | 0.371 -> 0.371 | 0.726 -> 0.726 | 0.587 -> 0.586 | 0.587 -> 0.586 |
| v2 | dense | markdown 300/50 | 0.227 -> 0.227 | 0.469 -> 0.469 | 0.356 -> 0.358 | 0.346 -> 0.349 |
| v2 | hybrid | markdown 300/50 | 0.375 -> 0.359 | 0.625 -> 0.609 | 0.513 -> 0.508 | 0.509 -> 0.502 |

By query group (Recall@5 / MRR) on v2 markdown 300/50: dense `id-` MRR 0.459 -> 0.467; hybrid v1
queries 0.694 / 0.573 -> 0.661 / 0.559. The other groups are unchanged.

None of the conclusions in ADRs 0005, 0006 and 0008 change: hybrid with the hashing embedder stays
below BM25, and the lexical reranker's gain over hybrid is slightly larger (MRR 0.502 -> 0.635).
The old numbers in those ADRs are kept as written on their dates; the README shows the current ones.

## Consequences

- Recorded results replay in any folder on any machine; CI checks it on every push.
- Any retriever or store added later must sort with `ranking_key` (or reproduce its order in SQL).
