# Driftwood benchmark

A small retrieval benchmark written for this repository, in two versions. This folder holds v1;
`v2/` holds v2 with the same layout (`corpus/`, `queries.jsonl`, `results.jsonl`). Versions are
never edited once they have recorded results; a larger set is a new version (ADR 0006).

- `corpus/`: seven documents describing **Driftwood, a fictional SQLite-backed job queue**. The
  product does not exist; the text was written for this benchmark so it can be committed and
  redistributed without licensing questions. Formats: Markdown, plain text and HTML.
- `queries.jsonl`: 31 questions, mostly paraphrased so that they do not repeat the wording of the
  answer, each judged by one or two evidence passages copied from the corpus with a grade
  (1 relevant, 2 important, 3 essential).
- `results.jsonl`: experiment records appended by `python -m rag_system evaluate ... --output`.

v2 (`v2/`):

- `corpus/`: the seven v1 files unchanged plus four new ones rich in exact identifiers:
  `error-codes.md`, `cli-reference.txt`, `settings-file.html` and `upgrading.md`.
- `queries.jsonl`: the 31 v1 queries unchanged, then 33 new ones. `id-` queries (20) name an
  exact identifier (error code, config key, CLI flag, version) that their evidence contains;
  `para-` queries (13) share no word with their evidence except function words.
- `results.jsonl`: dense, BM25 and hybrid on markdown 300/50 and recursive 1000/150, then BM25
  and hybrid again with their top 20 candidates reranked by the lexical-coverage baseline
  (ADR 0008).

Rules kept by `tests/test_evaluation_experiment.py`, for both versions unless noted:

- every passage occurs in exactly one document;
- passages are shorter than half the smallest chunk size in the recorded results;
- every recorded run (dense with the hashing embedder, BM25, hybrid, with or without the
  reranker) reproduces its metrics exactly, and each retrieval method has at least one recorded
  run;
- every reranked v2 row has exactly one row without a reranker for the same retriever and
  chunking to compare with;
- v2 contains every v1 document and query unchanged, and each new v2 query keeps the rule of
  its `id-` or `para-` prefix.

Changing a document or a query changes the corpus or dataset fingerprint, which makes earlier
records incomparable with new ones. Re-record the baselines in the same commit.
