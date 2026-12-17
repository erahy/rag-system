# ADR 0006: Driftwood v2, a larger benchmark beside v1

- Status: accepted
- Date: 2026-12-10

## Context

Driftwood v1 (ADR 0004) has 31 queries over 7 documents; one query moves a mean by about 0.03.
Its queries are mostly paraphrased, so it says little about the case keyword search exists for:
questions that name an exact identifier (an error code, a config key, a CLI flag, a version).
Reranking (roadmap steps 8-10) needs a larger set with both kinds of question. v1's corpus and
dataset are fingerprinted, and eight recorded rows plus the replay test depend on them.

## Decisions

### 1. A new version in its own folder; v1 is not edited

`benchmarks/driftwood/v2/` has its own `corpus/`, `queries.jsonl` and `results.jsonl`. Editing
v1 in place would change both fingerprints, make the eight recorded rows incomparable with
anything recorded afterwards, and fail the replay test until every row was re-recorded, which
would replace the history ADR 0004 set out to keep. A sibling version leaves v1 and its rows as
they are; both stay replayable, and each results file only holds runs of its own version.

v1 keeps its original paths (`benchmarks/driftwood/corpus`, ...), because the recorded rows name
them. A v3 would go in `benchmarks/driftwood/v3/` the same way.

### 2. v2 is a superset of v1

The v2 corpus is the seven v1 files, byte-identical, plus four new ones in the same fictional
product world, one per format: `error-codes.md` (codes `E1007` to `E4021`), `cli-reference.txt`
(flags such as `--max-jobs`, `--pages-per-step`), `settings-file.html` (`driftwood.toml` keys
such as `wal_autocheckpoint`) and `upgrading.md` (releases 2.3.0 to 3.0.0b1, deprecated
variables, schema versions). All content is invented for this repository.

The v2 dataset is the 31 v1 queries, unchanged and in the same order, followed by 33 new ones
(64 in all). Keeping the v1 queries means a v1 query can be compared between versions: the new
documents act as distractors for them.

### 3. How the new queries were written

Each new query id says how it was written, and the test suite enforces it:

- `id-` (20 queries): the question names an exact identifier (error code, config key, CLI flag,
  environment variable, version) that occurs in its evidence passage, e.g. "What does error
  E1042 mean?". This is the case BM25 should win.
- `para-` (13 queries): the question shares no word with its evidence after tokenization, other
  than a short list of function words (`a`, `the`, `to`, ...), e.g. "Which durability mode
  protects the newest entry if electricity fails abruptly?" for "FULL survives a power cut
  without losing the last committed job". This needs a semantic retriever; no token matcher can
  find the passage through the shared words because there are none.

Judging is unchanged from v1: one to three evidence passages per query, copied from the corpus,
graded 1 to 3. The existing checks run on v2 as well: every passage occurs in exactly one
document of the v2 corpus, and passages are shorter than half the smallest recorded chunk size.
Further tests require that v2 contains every v1 document and query unchanged and that every new
query is labelled `id-` or `para-` and meets its rule.

### 4. Six baselines, recorded with the CLI

Dense (hashing embedder, 256 dimensions), BM25 (k1 = 1.2, b = 0.75) and hybrid (RRF, k = 60,
50 candidates) on markdown 300/50 and recursive 1000/150, recorded with `python -m rag_system
evaluate ... --output benchmarks/driftwood/v2/results.jsonl`. The replay test re-runs them as it
does the v1 rows.

## Results

Recorded 2026-12-10; 11 documents, 64 queries:

| Retriever | Chunking | Size / overlap | Chunks | Recall@1 | Recall@5 | Recall@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| dense | markdown | 300 / 50 | 93 | 0.227 | 0.469 | 0.531 | 0.356 | 0.346 |
| bm25 | markdown | 300 / 50 | 93 | 0.477 | 0.750 | 0.797 | 0.624 | 0.630 |
| hybrid | markdown | 300 / 50 | 93 | 0.375 | 0.625 | 0.695 | 0.513 | 0.509 |
| dense | recursive | 1000 / 150 | 27 | 0.211 | 0.578 | 0.789 | 0.431 | 0.375 |
| bm25 | recursive | 1000 / 150 | 27 | 0.508 | 0.828 | 0.875 | 0.672 | 0.671 |
| hybrid | recursive | 1000 / 150 | 27 | 0.391 | 0.773 | 0.875 | 0.591 | 0.562 |

The dense and hybrid markdown 300/50 rows were re-recorded on 2026-12-17 after a tie-order fix;
see ADR 0011 for the current numbers.

Recall@5 / MRR by query group, computed from the recorded per-query metrics:

| Retriever | Chunking | v1 queries (31) | `id-` (20) | `para-` (13) |
|---|---|---|---|---|
| dense | markdown 300/50 | 0.500 / 0.379 | 0.675 / 0.459 | 0.077 / 0.095 |
| bm25 | markdown 300/50 | 0.806 / 0.739 | 1.000 / 0.768 | 0.231 / 0.157 |
| hybrid | markdown 300/50 | 0.694 / 0.573 | 0.825 / 0.665 | 0.154 / 0.115 |
| dense | recursive 1000/150 | 0.597 / 0.332 | 0.775 / 0.553 | 0.231 / 0.206 |
| bm25 | recursive 1000/150 | 1.000 / 0.824 | 0.950 / 0.765 | 0.231 / 0.161 |
| hybrid | recursive 1000/150 | 0.935 / 0.638 | 0.875 / 0.711 | 0.231 / 0.150 |

## Consequences

- The only embedder available when these rows were recorded is the token-hashing baseline (no
  semantic model, API key or Ollama server on the machine). It matches tokens without idf, so
  "dense" here is a weak lexical baseline, not a semantic retriever, and the `para-` group is
  near the floor for every method, as constructed. The rows show the shape of the benchmark; the
  first semantic-embedder run on v2 is the measurement the `para-` group exists for.
- BM25 finds every `id-` passage in the top five on markdown 300/50 but ranks it first for only
  12 of the 20 queries (MRR 0.768): for the other eight, a chunk that shares the question's
  other words or repeats the identifier ranks above the evidence. Reranking can be measured on
  exactly that gap.
- Equal-weight fusion with the hashing baseline is below BM25 on every group, as on v1.
- The four new documents lower BM25 on the v1 queries at markdown 300/50 (Recall@5 0.839 on v1,
  0.806 on the same queries in v2): the distractors work as intended.
- With 64 queries one query moves a mean by about 0.016; the `para-` group alone is still small
  (one query moves it by 0.077).
- v1 stays the reference for rows recorded before this ADR; new methods should be recorded on v2.
