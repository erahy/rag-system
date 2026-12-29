# ADR 0004: Experiment records and a committed benchmark

- Status: accepted
- Date: 2026-12-08

## Context

Hybrid retrieval and reranking must be measured against a baseline, not assumed to help
(roadmap steps 7-10). That needs a dataset committed to the repository, a way to record a run's
configuration and metrics, and a way to tell whether two recorded runs measured the same thing.
pgvector is still blocked (Docker did not start on 2026-12-07 or 2026-12-08), and none of this
depends on it.

## Decisions

### 1. A synthetic corpus written for the repository

`benchmarks/driftwood/` is documentation for a fictional job queue, written for this project, in
three of the supported formats. Public datasets were considered; a self-written corpus can be
committed without licence questions, is small enough to run in the unit test suite, and can be
extended with cases a later feature needs (e.g. exact identifiers for keyword search). Queries
are paraphrased where possible so a pure token-matching baseline does not score near 1.

### 2. Records carry content fingerprints

An `ExperimentRecord` stores the corpus fingerprint (SHA-256 over each document's path relative
to the corpus root and the hash of its normalized text) and the dataset fingerprint (SHA-256 of
the parsed queries' canonical JSON). Hashing normalized content rather than file bytes keeps the
fingerprint stable across `core.autocrlf` checkouts and folders. `comparable_with` checks corpus,
dataset and cut-offs before metrics are compared.

### 3. One JSON line per run, appended

Results files are JSON Lines, appended by the CLI (`--output`). History is kept; a new baseline
is a new line. Records hold no URLs, keys or absolute paths (paths are made relative to the
working directory, or reduced to a name), so they can be committed.

### 4. The recorded baselines are a regression test

A test re-runs every recorded hashing-embedder baseline and requires identical chunk counts and
metrics. Any change to normalization, chunking, the hashing embedder or the metrics that moves a
number fails until the baselines are re-recorded on purpose. Records from HTTP embedders (not
deterministic, need a server) are not re-run.

### 5. The experiment runner uses the exact in-memory store

`run_experiment` always indexes into `InMemoryVectorStore`. Exact search is the reference: an
approximate index would mix index error into retrieval-quality numbers. Storage benchmarks are a
separate concern.

## Consequences

- 31 queries over 7 documents is small: one query moves a mean by about 0.03. The set should
  grow before small differences are reported as improvements.
- Changing a corpus file or a query invalidates earlier records; they stay in the file but are no
  longer comparable, and the regression test fails until baselines are re-recorded.

## Addendum (2026-12-29): comparing two records query by query

Means hide which queries a change helped and which it hurt. `compare RESULTS BASELINE CANDIDATE` pairs the
queries of two rows by the rank of their first relevant chunk and counts better, worse and same, for all
queries and per query-id prefix.

- The records needed no new field: `per_query` holds each reciprocal rank, and its inverse is the rank.
  Rounding to six decimals keeps that exact below rank 1000, far deeper than any recorded cut-off.
- Rows are named by their position in the file, because two rows can have the same label (a re-recorded
  run). Rows that fail `comparable_with` are refused.
- An exact two-sided sign test stands beside the counts. It needs no assumption about how large a gain is,
  and shows that 9 better and 4 worse (p = 0.27) is weak evidence. It is not corrected for looking at several
  groups, and it ignores how far a query moved, which is why the MRR stands next to it.
- Only the first relevant chunk counts. A query with several passages can change its recall while its row
  says "same".
