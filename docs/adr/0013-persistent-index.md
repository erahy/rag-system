# ADR 0013: Index a corpus into pgvector once, reuse it in ask and serve

- Status: accepted
- Date: 2026-12-17
- Builds on: ADR 0009 (`serve` builds the index at startup), ADR 0012 (pgvector store)
- Amended: 2026-12-22 (decision 7: a connection pool)

## Context

ADR 0012 added `PgVectorStore`, but every command still built an in-memory store and embedded the
whole corpus in every process. With a hosted or local embedding model that is the expensive part
of `ask` and of every `serve` start. The store had to become selectable, and a corpus had to be
embedded once and then reused, without silently mixing chunks of different models or chunkings.

## Decisions

### 1. Settings and one factory

`StorageSettings` (`RAG_STORAGE__*`): `backend` `memory` (default) or `pgvector`, `database_url`
as `SecretStr` (connection strings hold passwords; a blank value is unset and the pgvector backend
then fails validation with the variable's name), `collection` with the name rule ADR 0012 already
enforced. `build_store(settings, embedder, chunking=...)` returns an empty in-memory store or the
named collection. psycopg is imported only for the pgvector backend, so the memory backend keeps
working without the optional extra. The in-memory first-stage retriever is built through the same
factory.

### 2. An explicit `index` command; `ask` and `serve` do not write

`index <corpus>` ingests and chunks the corpus, embeds only the chunks whose ids the collection
lacks, and deletes stored chunks that are no longer in the corpus. Chunk ids already hash the
source and the span, so a re-run after no change embeds nothing, and a changed file costs only its
own chunks. Chunks are stored in batches of 256, each in one transaction, so an interrupted run
keeps its progress.

`ask`, `evaluate-answers` and `serve` with the pgvector backend only read. At start they compare the
collection's chunk ids with the corpus's; any difference stops them with exit code 2 and the
`index` command to run. Writing from `serve` was rejected: a server start would then sometimes
take minutes and spend embedding calls without anyone having asked for it, and two processes could
index the same collection at once.

### 3. Collections refuse other settings instead of mixing

A collection already recorded its embedding model and dimension (ADR 0012). It now also records
its chunking settings as canonical JSON in a nullable `rag_collections.chunking` column (added with
`ADD COLUMN IF NOT EXISTS`, so collections from before keep working; the first opener that states a
chunking records it). Opening it with another chunking raises `ChunkingMismatchError`, which the
CLI reports with exit code 2 and the advice to use another `RAG_STORAGE__COLLECTION`. Without this,
`index` with other settings would have replaced every chunk, and `ask` would have stopped with a
less useful out-of-date error. Dropping and rebuilding a collection is left to the user (or a new
name); there is no `--replace` option yet.

(Changed on 2026-12-21: a `collections` command lists every collection with its chunk count,
embedding model and chunking, and `collections --drop NAME --yes` deletes one, so a stale
collection no longer needs SQL. Without `--yes` it only prints what it would delete and exits
with code 2, because a dropped collection costs a full re-embedding. Both read the registry
without creating anything, so they work on a database `index` has never touched; the drop takes
the same advisory lock as collection setup and removes the table and the registration in one
transaction, including a registration whose table is already gone or a table left without one.
There is still no `--replace` on `index`: drop, then index again.)

### 4. Only dense vectors come from the database

The commands still read and chunk the corpus files at start. They need the documents anyway
(citations resolve sources and offsets against them), chunking is cheap, and it lets the id check
above prove that the stored vectors belong to exactly these chunks. BM25 keeps building its
in-memory index from those chunks, and hybrid fuses it with dense retrieval over pgvector. Loading
chunk texts back from the database for BM25 was rejected: it would give the same chunks at more
cost, and persisting BM25 statistics is a separate problem with no measured need on this corpus
size. `--retriever bm25` never opens the database.

### 5. `evaluate` stays in memory

Recorded benchmark rows are replayed exactly by a test; pgvector's single-precision scores reorder
near-ties (ADR 0012). `evaluate` therefore always uses the exact in-memory store and prints a note
when the backend is `pgvector`.

### 6. Failures

Connection failures, including a connection lost after start, are `StorageUnavailableError` (moved
to `storage/base.py` so the API can map it without importing psycopg). The CLI exits with code 2
and names `RAG_STORAGE__DATABASE_URL`; `serve` answers 503 `vector_store_unavailable` with no
connection details. The password never appears in messages: psycopg's errors name the host and
user only.

### 7. A small connection pool per store (2026-12-22)

`serve` runs its endpoints in FastAPI's thread pool (ADR 0009), and until now every thread used the
store's one connection, which psycopg serializes: concurrent `/search` requests queued on it, and a
connection lost to a database restart stayed lost until `serve` was restarted. `PgVectorStore` now
takes its connections from a `psycopg_pool.ConnectionPool` (the `psycopg-pool` package, in the
`pgvector` extra): it starts with one, grows to `RAG_STORAGE__POOL_SIZE` (default 5) while calls
overlap, and checks a connection when handing it out, so a restarted database is reconnected on the
next request.

- Setup (extension, registry, model and chunking checks) runs on a connection of its own before the
  pool opens. A wrong address or password then fails at once with the server's reason; a pool would
  retry in the background and report only a timeout.
- A request that finds every connection busy waits up to 30 seconds, then fails with
  `StorageUnavailableError`, which `serve` answers with 503 `vector_store_unavailable`, the same as
  an unreachable database. A queue without a limit would turn overload into requests that never end.
- `index` and `ask` use the same store, so they open one pooled connection as well (plus the setup
  one, closed at once). Nothing in them runs concurrently, so the pool never grows there.
  `collections` keeps its single direct connection.
- The size is per process. Several `serve` processes against one database need `POOL_SIZE` times
  their number below PostgreSQL's `max_connections` (100 by default).

Considered and rejected: one connection per request (a TCP and authentication round trip on every
search), and a configurable wait time (nothing asks for one yet; `pool_timeout` is a constructor
argument for callers and tests).

## Consequences

- `ask` and `serve` with dense or hybrid retrieval start without embedding the corpus; a test
  restarts a real `serve` process and checks that no stored row was rewritten (PostgreSQL `xmin`).
- `VectorStore` gained `chunk_ids()` and `delete(ids)`; both stores implement them.
- `serve` answers concurrent searches on up to `RAG_STORAGE__POOL_SIZE` connections (decision 7).
  Checked in CI with 16 concurrent `/search` requests on a pool of 3 and, by hand on a local
  PostgreSQL 16 without pgvector, three connections held at once, a fourth caller refused after the
  wait, and reconnection after a database restart.
- Running `index` while `serve` is up can make the server return chunks of files it did not load;
  restart `serve` after re-indexing.
- Chunk ids hash the absolute source path (known limitation), so a moved corpus is indexed again.
