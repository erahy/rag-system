# ADR 0012: pgvector store with exact search

- Status: accepted
- Date: 2026-12-17
- Builds on: ADR 0001 (pgvector planned), ADR 0003 (`VectorStore` contract), ADR 0011 (tie order)

## Context

Roadmap step 5 asked for persistent vector storage. ADR 0001 chose PostgreSQL with pgvector. It was
blocked until Docker ran on the development machine (2026-12-17).

## Decisions

### 1. Same contract as the in-memory store

`PgVectorStore` implements `VectorStore` unchanged: upsert by chunk id, `search(query, k, where)`
best first, `EmbeddingMismatchError` for vectors of another size. Vectors are L2-normalized before
they are stored, so the negative inner product operator (`<#>`) gives the cosine similarity.

### 2. One table per collection, bound to one model

A collection is a table `rag_chunks_<name>` plus a row in `rag_collections` with its model name and
dimension. Opening an existing collection with another model or dimension raises
`EmbeddingMismatchError`, as mixing models makes scores meaningless. Names are restricted to
`[a-z][a-z0-9_]{0,39}` and composed with `psycopg.sql.Identifier`, never with string formatting.
First-time setup runs under a transaction-scoped advisory lock, so two processes creating the same
collection do not race.

### 3. Exact search first, no approximate index

There is no HNSW or IVFFlat index yet: every query scans the collection, so pgvector is checked
against the in-memory store on the committed benchmark rather than tuned blind. An approximate index
is a later, measured step (recall against this exact baseline).

### 4. Tie order as ADR 0011, text compared byte-wise

`ORDER BY score DESC, text COLLATE "C", start_offset, id`. The "C" collation compares UTF-8 bytes,
which is code-point order, the same as Python string comparison, independent of the database locale.

### 5. Single precision is accepted and measured, not hidden

pgvector's `vector` type stores 32-bit floats. Scores differ from the in-memory store (64-bit) by
about 1e-8, so two chunks whose scores tie exactly in memory can come back in either order. On
Driftwood v2 (markdown 300/50, hashing embedder, 64 queries) 6 of 640 top-10 positions hold another
member of such a near-tie (score difference at most 1e-6), and none differs otherwise. The test
checks exactly that, instead of claiming identical rankings. Recorded benchmark rows keep using the
in-memory store, which stays the exact reference.

### 6. Filters

Metadata conditions use jsonb containment (`metadata @> {...}`), `document_id` a column comparison.
One difference from the in-memory `matches`: jsonb never treats `true` as equal to `1`, while Python
does. Neither the ingestion pipeline nor the datasets mix the two.

### 7. Driver and test setup

psycopg 3 (binary wheels) as the optional `pgvector` extra, also in `dev` for tests and type checks.
`compose.yaml` runs `pgvector/pgvector:0.8.1-pg16` on 127.0.0.1:5442 with local-only credentials; CI
runs the same image as a service container. The tests read `PGVECTOR_TEST_DSN` (not `RAG_*`, which
the test fixtures clear) and are skipped without it. Each test uses its own collection and drops it.

## Consequences

- The store exists and is tested, but the CLI, the API and `run_experiment` still build the
  in-memory store; selecting pgvector there (settings, a `--store` option, an ingest-once index that
  survives restarts) is the next step.
- One connection per store, no pool; the API will need one before it uses this store. (Done
  2026-12-22: ADR 0013, decision 7.)
