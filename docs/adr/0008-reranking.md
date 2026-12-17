# ADR 0008: Reranking stage and a lexical baseline reranker

- Status: accepted
- Date: 2026-12-14

## Context

Roadmap step 8 is reranking: reorder the first-stage results with a second scorer before they
are used. ADR 0006 pointed at the gap to measure it on: BM25 finds every `id-` passage of
Driftwood v2 in the top five but ranks it first for only 12 of the 20 queries. No reranking
model, API key or model server is available in this environment, and the project measures every
retrieval change against recorded baselines (ADR 0004). The stage therefore has to be wired,
tested and recorded with something deterministic, in a way that lets a model-backed reranker be
added later without touching evaluation, the CLI or the record format again.

## Decisions

### 1. A `Reranker` protocol over hits, not over text pairs

```python
class Reranker(Protocol):
    @property
    def name(self) -> str: ...
    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[RerankedHit]: ...
```

A reranker gets the first-stage hits, best first, and returns at most `top_k` of them. It only
reorders candidates and equal scores keep their first-stage order, so the output is
deterministic. `RerankedHit` is a named tuple `(chunk, score, retrieval_rank, retrieval_score)`:
the first two fields line up with `SearchHit`, and the first-stage rank and score stay available
for debugging and for later analysis (how far did a chunk move?). `SearchHit` itself is
unchanged, so stores and retrievers are not affected.

### 2. Composition as a `Retriever`

`RerankingRetriever(retriever, reranker, candidate_depth=20)` takes `max(k, candidate_depth)`
hits from any retriever with the same metadata filter, reranks them and returns `k` plain
`SearchHit`s carrying the reranker's scores. Because it satisfies the `Retriever` protocol,
`evaluate_retrieval`, `run_experiment` and `generate_answer` need no special case;
`retrieve_reranked` returns the same hits with their first-stage rank and score. Its name nests
the parts, e.g. `rerank:lexical-coverage:idw=2,depth=20[bm25:k1=1.2,b=0.75]`, so a record's
`retriever` string says exactly what ran. Candidate depth follows the convention of the fusion
depth (ADR 0005): a depth below `k` is raised to `k` rather than rejected.

### 3. One baseline reranker, labelled as lexical

`LexicalCoverageReranker` (`lexical_coverage`) scores a candidate by how much of the query it
contains:

```
score = (matched terms + w * matched identifiers) / (terms + w * identifiers)
```

Terms are the query's distinct tokens under the BM25 tokenizer (ADR 0005). An identifier is a
whitespace-separated piece of the query that contains a digit or an underscore, starts with a
hyphen or has a dot between word characters (`E1042`, `wal_autocheckpoint`, `--max-jobs`,
`driftwood.toml`, `3.0.0`); it matches when it occurs in the chunk exactly, after NFKC and
casefolding, and not inside a longer word. `w` (`identifier_weight`) defaults to 2. Ties keep
the first-stage order.

It is a term-matching heuristic, not a neural or cross-encoder model, and the code, the CLI
help, the settings and the README say so. It was chosen because it is deterministic (recorded
rows replay exactly), needs no dependency, and targets the one gap the benchmark was known to
have. Its weaknesses are part of the baseline: no idf, no term frequency, no stemming, no
notion of meaning. The identifier rule is a general one, written before the runs and not
derived from the benchmark's own check for `id-` queries.

### 4. Settings, factory and CLI

`RerankingSettings` (`RAG_RERANKING__*`: `provider`, `candidate_depth`, `identifier_weight`)
and `build_reranker(settings)` mirror the embedding and generation groups. Reranking is off by
default and switched on per command: `evaluate` and `ask` take `--reranker lexical_coverage`
and `--rerank-depth N`; the settings group supplies the parameters. `--rerank-depth` without
`--reranker` is a usage error. A model-backed reranker would be a new provider value, a new
class and the fields it needs (model name, base URL); nothing else changes.

### 5. Record schema 3

`ExperimentRecord.reranking` holds the reranking settings, or `None` when nothing was reranked;
the schema version is 3. Schema 1 and 2 rows have no such field and load with `None`, which is
what they were, so the 14 earlier rows are untouched on disk and still replay. `retrieval` keeps
describing the first stage, so a reranked row can be matched to its baseline by equal
`retrieval` and `chunking`; a test requires exactly one such baseline for every reranked row.

### 6. Defaults fixed before measuring, one run per configuration

Candidate depth 20 and identifier weight 2 were set before the first run, each of the four
configurations was run once with the CLI, and nothing was adjusted afterwards. With 64 queries
any tuning of two parameters would be fitted to the test set (the argument of ADR 0005 against
tuned fusion weights).

## Results

Recorded 2026-12-14 on Driftwood v2 (11 documents, 64 queries), appended to
`benchmarks/driftwood/v2/results.jsonl`. Rows without a reranker are the ones from ADR 0006:

| Retriever | Reranker | Chunking | Recall@1 | Recall@3 | Recall@5 | Recall@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| bm25 | none | markdown 300/50 | 0.477 | 0.695 | 0.750 | 0.797 | 0.624 | 0.630 |
| bm25 | lexical_coverage | markdown 300/50 | 0.531 | 0.719 | 0.727 | 0.797 | 0.644 | 0.660 |
| hybrid | none | markdown 300/50 | 0.375 | 0.562 | 0.625 | 0.695 | 0.513 | 0.509 |
| hybrid | lexical_coverage | markdown 300/50 | 0.531 | 0.680 | 0.695 | 0.727 | 0.610 | 0.635 |
| bm25 | none | recursive 1000/150 | 0.508 | 0.797 | 0.828 | 0.875 | 0.672 | 0.671 |
| bm25 | lexical_coverage | recursive 1000/150 | 0.539 | 0.773 | 0.805 | 0.906 | 0.683 | 0.686 |
| hybrid | none | recursive 1000/150 | 0.391 | 0.664 | 0.773 | 0.875 | 0.591 | 0.562 |
| hybrid | lexical_coverage | recursive 1000/150 | 0.492 | 0.773 | 0.789 | 0.891 | 0.656 | 0.652 |

The hybrid markdown 300/50 row without a reranker was re-recorded on 2026-12-17 after a tie-order
fix; see ADR 0011 for the current numbers.

Recall@5 / MRR by query group, computed from the recorded per-query metrics:

| Retriever | Reranker | Chunking | v1 queries (31) | `id-` (20) | `para-` (13) |
|---|---|---|---|---|---|
| bm25 | none | markdown 300/50 | 0.806 / 0.739 | 1.000 / 0.768 | 0.231 / 0.157 |
| bm25 | lexical_coverage | markdown 300/50 | 0.758 / 0.715 | 1.000 / 0.900 | 0.231 / 0.159 |
| hybrid | none | markdown 300/50 | 0.694 / 0.573 | 0.825 / 0.665 | 0.154 / 0.115 |
| hybrid | lexical_coverage | markdown 300/50 | 0.726 / 0.703 | 1.000 / 0.875 | 0.154 / 0.103 |
| bm25 | none | recursive 1000/150 | 1.000 / 0.824 | 0.950 / 0.765 | 0.231 / 0.161 |
| bm25 | lexical_coverage | recursive 1000/150 | 0.952 / 0.753 | 1.000 / 0.900 | 0.154 / 0.197 |
| hybrid | none | recursive 1000/150 | 0.935 / 0.638 | 0.875 / 0.711 | 0.231 / 0.150 |
| hybrid | lexical_coverage | recursive 1000/150 | 0.919 / 0.706 | 1.000 / 0.900 | 0.154 / 0.140 |

## Consequences

- The baseline does what it was aimed at and no more. On the `id-` queries it lifts BM25's MRR
  from about 0.77 to 0.90 on both chunkings (Recall@1 0.575 to 0.775). On the 31
  natural-language v1 queries it lowers BM25 (MRR 0.739 to 0.715 and 0.824 to 0.753), because
  coverage counts `how`, `for` and `the` like any other term and BM25's idf does not. Overall,
  BM25 with the reranker gains 0.015 to 0.030 MRR and loses 0.023 Recall@5: a mixed result
  within a few queries, not a general improvement.
- Hybrid gains more (MRR +0.126 and +0.090), but the hybrid rows fuse BM25 with the
  token-hashing embedder, so the reranker mainly removes noise that fusion added; reranked
  hybrid does not beat reranked BM25 on any metric in the table.
- The `para-` group is unchanged in substance (one query worse at Recall@5 on recursive
  1000/150). No lexical reranker can find a passage that shares no word with the question.
- Reranking is therefore not switched on by default. The recorded rows are the reference a
  model-backed reranker has to beat, on the v1 queries in particular.
- At 27 chunks (recursive 1000/150) a depth of 20 covers most of what BM25 returns, so depth is
  only a real cut-off on the 93-chunk markdown runs. Depth and identifier weight have not been
  varied.
- The identifier boundary treats a hyphen as a separator, so `--max-jobs` also matches inside
  `--max-jobs-total`; a number in a question (`5`) counts as an identifier.
- Rerankers are synchronous and raise only `ValueError` for bad arguments. A reranker that calls
  a model will need its own typed provider errors, as the embedding and chat clients have, and
  CLI handling for them.
