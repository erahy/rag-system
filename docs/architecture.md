# Architecture

How a corpus becomes an index, how a question becomes a cited answer, and which module does each step.
The reasons behind the choices are in the [decision records](adr/).

## Indexing

```mermaid
flowchart TD
    files["Corpus folder<br/>txt, md, html, pdf"] --> ingest["ingestion<br/>load and normalize"]
    ingest -->|"broken or unsupported files"| failures["Failure list"]
    ingest -->|"Document"| chunk["chunking<br/>fixed, recursive or markdown"]
    chunk -->|"Chunk with exact offsets"| bm25["retrieval<br/>BM25 index in memory"]
    chunk --> embed["embeddings<br/>hashing or HTTP"]
    embed -->|"vectors"| store["storage<br/>in memory or pgvector"]
```

- `corpus_index.build_corpus_index` runs all of it for `ask`, `serve`, `evaluate-answers` and `demo`. Which of
  the two branches run depends on the retrieval method: BM25 alone never embeds, dense alone builds no BM25
  index, hybrid needs both.
- One bad file does not stop an index. It is listed as a failure, and `serve` counts it in `/health`. A
  recorded experiment (`evaluate`) does refuse to run, because its corpus would not be the one it names.
- With pgvector, `corpus_index.index_corpus` (the `index` command) embeds only the chunks the collection lacks
  and deletes the ones no longer in the corpus. The other commands then read and chunk the files again, for
  BM25 and the citations, but embed nothing. A collection that does not hold exactly the corpus's chunks is
  refused.

## Answering a question

```mermaid
flowchart TD
    question["Question and filters"] --> filter["documents<br/>filters become document ids"]
    filter --> dense["retrieval<br/>dense search"]
    filter --> keyword["retrieval<br/>BM25 search"]
    dense --> fuse["retrieval<br/>reciprocal rank fusion"]
    keyword --> fuse
    fuse --> rerank["reranking<br/>optional: lexical or HTTP"]
    rerank -->|"top k hits"| context["generation<br/>numbered passages in a character budget"]
    context -->|"passages 1 to n"| model["generation<br/>chat model"]
    context -->|"nothing fits"| declined["Declined answer<br/>model not called"]
    model -->|"text with markers"| cite["generation<br/>parse and check citations"]
    cite --> answer["Answer<br/>citations, invalid markers, dropped passages"]
```

The diagram shows hybrid retrieval. With `dense` or `bm25` only that search runs and there is nothing to fuse.

- A retriever with a reranker is itself a `Retriever`, so generation, the API and the evaluation do not know
  whether one is there. It asks the first stage for more candidates than the caller wants (20 by default).
- A citation is checked, not trusted: every `[n]` in the reply must name a passage that was sent, and resolves to
  a document, a character span and, for a PDF, its pages. Markers that name nothing and answers without citations
  are reported.
- `POST /search` stops after retrieval; `POST /ask` and the `ask` command run the whole path through
  `generation.generate_answer`.

## Modules

A test compares the "Uses" column with the imports in `src/rag_system`, so it is the real dependency graph. It
has no cycles.

| Module | Does | Uses | Decisions |
| --- | --- | --- | --- |
| `config` | Settings from the environment, validated | nothing | |
| `models` | `Document` and `Chunk` with exact offsets | nothing | [0001](adr/0001-architecture-and-module-boundaries.md), [0016](adr/0016-pdf-pages-in-citations.md) |
| `observability` | JSON log lines with a request id | nothing | [0009](adr/0009-http-api-and-structured-logging.md) |
| `_http` | One retrying POST for the three HTTP clients | nothing | [0014](adr/0014-http-reranker.md) |
| `ingestion` | Files to normalized documents, failures as data | `models` | [0001](adr/0001-architecture-and-module-boundaries.md) |
| `chunking` | Documents to chunks, three strategies | `config`, `models` | [0001](adr/0001-architecture-and-module-boundaries.md) |
| `embeddings` | Text to vectors | `_http`, `config`, `models` | [0002](adr/0002-embedding-providers.md) |
| `storage` | Vectors and nearest-neighbour search | `config`, `embeddings`, `models` | [0003](adr/0003-retrieval-evaluation.md), [0012](adr/0012-pgvector-store.md) |
| `retrieval` | Dense, BM25 and hybrid search | `embeddings`, `models`, `storage` | [0005](adr/0005-keyword-and-hybrid-retrieval.md), [0011](adr/0011-machine-independent-tie-order.md) |
| `documents` | Titles, source labels, document filters | `models`, `storage` | [0017](adr/0017-document-filters.md) |
| `reranking` | Second-stage ordering of candidates | `_http`, `config`, `models`, `retrieval`, `storage` | [0008](adr/0008-reranking.md), [0014](adr/0014-http-reranker.md) |
| `generation` | Context, prompt, chat model, citations | `_http`, `config`, `documents`, `models`, `retrieval`, `storage` | [0007](adr/0007-generation-and-citations.md) |
| `corpus_index` | Wires a corpus folder into a retriever | `chunking`, `config`, `embeddings`, `ingestion`, `models`, `reranking`, `retrieval`, `storage` | [0013](adr/0013-persistent-index.md) |
| `evaluation` | Metrics, experiment records, answer scores | `chunking`, `config`, `corpus_index`, `embeddings`, `generation`, `ingestion`, `models`, `reranking`, `retrieval`, `storage` | [0003](adr/0003-retrieval-evaluation.md), [0004](adr/0004-experiment-records.md), [0010](adr/0010-answer-evaluation.md), [0018](adr/0018-judged-answers.md) |
| `api` | The same pipeline over HTTP, with metrics | `config`, `corpus_index`, `documents`, `embeddings`, `generation`, `models`, `observability`, `reranking`, `retrieval`, `storage` | [0009](adr/0009-http-api-and-structured-logging.md) |
| `demo` | The demo without a model server | `config`, `corpus_index`, `embeddings`, `evaluation`, `generation` | |
| `cli` | Every command | `api`, `chunking`, `config`, `corpus_index`, `demo`, `embeddings`, `evaluation`, `generation`, `ingestion`, `observability`, `reranking`, `retrieval`, `storage` | |

What the graph is meant to keep true:

- The pipeline never depends on its evaluation. `api` and everything below it can run without `evaluation`;
  only `demo` and `cli` use both.
- Stages meet through protocols (`Chunker`, `Embedder`, `VectorStore`, `Retriever`, `Reranker`, `ChatModel`)
  and the models in `models` and `storage.base`. Vendor details stay inside one client module per protocol.
- `_http` is the only shared network code. It does the retries, and it keeps API keys out of error messages.

## Where errors go

| Failure | CLI | HTTP API |
| --- | --- | --- |
| No model configured | exit code 2, nothing was run | 503 |
| Chat server unreachable | exit code 2 | 503 |
| Embedding or rerank server unreachable | exit code 1 | 503 |
| A model server answers, but not usably | exit code 1 | 502 |
| Vector database unreachable | exit code 2 | 503 |

The CLI column is for `ask`. `evaluate-answers` exits with 1 once it has scored something, and keeps the scores.

Error responses never contain provider details; those are in the log under the same request id.
`tests/test_serve_models.py` runs `serve` against scripted embedding, rerank and chat servers and lets each fail in turn.
