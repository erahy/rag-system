# Module by module

What each part of `rag_system` does, and the rules it follows. [architecture.md](architecture.md) shows how the
parts fit together, the [README](../README.md) how to use them.

- **Configuration** (`rag_system.config`): typed settings loaded from the environment
  (`RAG_` prefix) or a `.env` file, validated on load.
- **Domain models** (`rag_system.models`): `Document` and `Chunk` with deterministic ids.
  Every chunk stores exact character offsets into its document's normalized text
  (`document.text[chunk.start:chunk.end] == chunk.text`), which citations point to. For PDFs,
  `document.pages_of(start, end)` gives the pages of any span.
- **Ingestion** (`rag_system.ingestion`): loaders for `.txt`, `.md`/`.markdown`,
  `.html`/`.htm` and `.pdf`, chosen by file extension through a small registry, plus
  pure text-normalization functions. Ingesting a directory collects per-file failures
  (unsupported types, unreadable or non-UTF-8 files, broken PDFs, files with no text)
  instead of stopping at the first bad file. Hidden files and directories (`.git`,
  `.venv`, ...) are skipped. Text files must be UTF-8; PDFs need a text layer (no OCR).
- **Chunking** (`rag_system.chunking`): three strategies behind one `Chunker` protocol:
  - `fixed`: fixed-size character windows with overlap.
  - `recursive`: splits on paragraphs, then lines, sentences and words so that no chunk
    exceeds the size limit, then packs neighbouring pieces with overlap.
  - `markdown`: splits on ATX headings (`#` to `######`, ignoring fenced code) and
    stores the heading path (for example `Install > Linux`) in chunk metadata; long
    sections are split recursively.
- **Embeddings** (`rag_system.embeddings`): an `Embedder` protocol (`embed_documents`,
  `embed_query`, `dimensions`, `model_name`) with two providers, selected by
  `build_embedder(settings.embeddings)`:
  - `hashing` (default): deterministic feature hashing into an L2-normalized vector.
    Identical across processes and machines, needs no network. It is a baseline and test
    embedder, not a semantic model.
  - `openai_compatible`: HTTP client for `POST {base_url}/embeddings`, the request shape
    used by OpenAI and by local servers such as Ollama, vLLM and LM Studio. Batches
    requests, keeps input order, validates the response (count, indices, dimensions,
    finite numbers) and retries 429, 5xx and network errors with capped exponential
    backoff. Puts a configured prefix in front of queries and of documents, for models trained
    with them (nomic-embed-text, e5). Its tests use a mocked transport; it has not been run
    against a live service in this repository.

  `embed_chunks(embedder, chunks)` returns `(chunk_id, vector)` pairs.
- **Vector storage** (`rag_system.storage`): a `VectorStore` protocol (upsert by chunk id,
  `search(query_vector, k, where)` with exact-match metadata filters and a `document_id`
  filter) and `InMemoryVectorStore`, exact brute-force cosine search. A store is bound to one
  embedding model and dimension and refuses vectors from another. It is meant for tests, small
  corpora and as the exact reference for evaluation. `PgVectorStore`
  (`rag_system.storage.pgvector`, install the `pgvector` extra) keeps the same contract in
  PostgreSQL with pgvector: one table per collection, bound to its embedding model and dimension,
  upserts in one transaction, jsonb metadata filters, exact cosine search with the same tie order.
  pgvector stores single-precision floats, so scores differ from the in-memory store by about
  1e-8 and exact ties can come back in another order: on Driftwood v2, 6 of 640 top-10 positions
  hold another member of a near-tie, and no other position differs (a test checks this). See ADR
  0012. `RAG_STORAGE__BACKEND=pgvector` selects it for `ask`, `evaluate-answers` and `serve`, after
  the `index` command has embedded the corpus into a collection once (see
  [Persistent index with pgvector](../README.md#persistent-index-with-pgvector) and ADR 0013).
- **Retrieval** (`rag_system.retrieval`): three retrievers behind one `Retriever` protocol
  (`retrieve(query, k, where)`, best first, ties ordered by chunk text and offset, same metadata and
  `document_id` filters; `rag_system.documents.resolve_filter` turns conditions on a document's
  source, title or media type into document ids, see [ADR 0017](adr/0017-document-filters.md)):
  - `DenseRetriever(embedder, store)`: indexes chunks in a vector store and returns the
    nearest ones for a query.
  - `BM25Retriever(k1=1.2, b=0.75)`: Okapi BM25 over an in-memory inverted index. Tokens are
    casefolded runs of letters and digits, with no stemming or stop words. Chunks that share no
    term with the query are not returned.
  - `HybridRetriever([dense, bm25], rrf_k=60, candidate_depth=50)`: reciprocal rank fusion of
    two or more retrievers; each contributes its top `max(k, candidate_depth)` results.

  See [ADR 0005](adr/0005-keyword-and-hybrid-retrieval.md).
- **Reranking** (`rag_system.reranking`): a `Reranker` protocol (`rerank(query, hits, top_k)`,
  returning each hit with its new score and its first-stage rank and score) and
  `RerankingRetriever(retriever, reranker, candidate_depth=20)`, which takes the top
  `max(k, candidate_depth)` hits from any retriever, reranks them and returns `k`; it is itself a
  `Retriever`, so evaluation and `ask` use it unchanged. Two rerankers exist.
  `LexicalCoverageReranker` (`lexical_coverage`), is a deterministic lexical baseline: the share
  of the query's distinct terms a chunk contains, with exact identifier matches (`E1042`,
  `--max-jobs`, `wal_autocheckpoint`) weighted double and ties left in first-stage order. It is
  not a neural or cross-encoder model; it is the floor a model-backed reranker has to beat.
  `HttpReranker` (`http`) sends the query and the candidates to a rerank server
  (`POST {base_url}/rerank`, the request shape documented by Jina, Cohere, vLLM and llama.cpp) with
  retries and typed errors. **It has only been tested against mocked and scripted servers**: no
  reranking model has run, so the benchmark has no row for it. See [ADR 0008](adr/0008-reranking.md) and
  [ADR 0014](adr/0014-http-reranker.md).
- **Retrieval evaluation** (`rag_system.evaluation`): Recall@k, Precision@k, MRR and graded
  nDCG@k, plus a JSONL dataset format and `evaluate_retrieval(retriever, dataset)`, which
  returns per-query metrics (with found and missed evidence) and means. Queries are judged by
  short evidence passages a relevant chunk must contain, not by chunk ids, so one dataset
  stays valid across machines and chunking settings. See
  [ADR 0003](adr/0003-retrieval-evaluation.md).
- **Reproducible experiments** (`rag_system.evaluation.experiment`): `run_experiment` ingests a
  corpus, chunks and indexes it, evaluates a dataset and returns an `ExperimentRecord` with the
  configuration, the package version, mean and per-query metrics, missed passages, and content
  fingerprints of the corpus and dataset (independent of line endings and checkout location),
  so two records can be checked for comparability before their metrics are compared. Records
  are appended to a JSON Lines results file. See [ADR 0004](adr/0004-experiment-records.md).
- **Benchmark** (`benchmarks/driftwood/`): a small synthetic corpus (documentation for a
  fictional job queue, in Markdown, text and HTML) in two fingerprinted versions: v1 (7
  documents, 31 judged queries) and v2 (`v2/`: 11 documents, 64 queries mixing exact-identifier
  and paraphrased questions), each with its recorded baselines (v2 also with reranked rows). A
  test re-runs every recorded row of both versions and requires identical metrics, on any machine
  and in any checkout folder (CI runs it on Linux; ADR 0011).
- **Generation with citations** (`rag_system.generation`): a synchronous `ChatModel` protocol
  (`complete(messages) -> str`) with `OpenAICompatibleChatModel`, an HTTP client for
  `POST {base_url}/chat/completions` (OpenAI, Ollama, vLLM, LM Studio) with the same retry,
  validation and key handling as the embeddings client. `generate_answer` retrieves the top
  chunks, numbers them `[1]..[n]` within a character budget (lower-ranked passages that do not
  fit are dropped and reported), asks the model to answer only from them with `[n]` markers or
  reply "I don't know based on the provided context.", and maps every marker back to the chunk's
  document, exact character span and, for PDFs, its pages. Out-of-range markers and answers without citations are
  reported, not hidden. `ScriptedChatModel` is a deterministic test double that replays canned
  replies; it is not a language model. See [ADR 0007](adr/0007-generation-and-citations.md).
- **Answer evaluation** (`rag_system.evaluation.answers`): asks the chat model every query of a
  judged dataset and scores the citations against the judged evidence (citation precision,
  evidence coverage, invalid markers, uncited and declined answers), split by whether the evidence
  was in the context at all. No judge model is used, and no real model has been scored yet. See
  [Evaluating answers](../README.md#evaluating-answers) and [ADR 0010](adr/0010-answer-evaluation.md).
- **CLI**: `python -m rag_system ingest <path>` prints document and chunk counts and
  any failures; `python -m rag_system evaluate <corpus> <dataset>` runs one experiment and
  prints its metrics (`--retriever dense|bm25|hybrid`, default `dense`; `--bm25-k1`,
  `--bm25-b`, `--rrf-k`, `--candidate-depth`; `--reranker lexical_coverage` or `http` with
  `--rerank-depth N`, off by default; `--output results.jsonl` appends the record);
  `python -m rag_system compare results.jsonl 2 7` shows which queries one recorded run ranks better or
  worse than another (see [Reranking](../README.md#reranking-lexical-baseline));
  `python -m rag_system ask <corpus> "<question>"` answers a question with numbered citations
  (BM25 by default, same retriever and reranker options); `python -m rag_system evaluate-answers
  <corpus> <dataset>` scores a chat model's answers on a dataset (`--judge` adds groundedness and
  relevance graded by a model); `python -m rag_system serve <corpus>`
  serves the same pipeline over HTTP.
- **HTTP API** (`rag_system.api`): a FastAPI app with `GET /health`, `POST /search`,
  `POST /ask` and `GET /metrics` over an index built once at startup, with one error format and no internal details
  in error responses. See [Serving over HTTP](../README.md#serving-over-http) and
  [ADR 0009](adr/0009-http-api-and-structured-logging.md).
- **Structured logging** (`rag_system.observability`): JSON lines with a request id that follows
  each request through retrieval and the model clients. Used by `serve`.
