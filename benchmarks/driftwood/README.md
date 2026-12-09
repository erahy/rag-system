# Driftwood benchmark

A small retrieval benchmark written for this repository.

- `corpus/`: seven documents describing **Driftwood, a fictional SQLite-backed job queue**. The
  product does not exist; the text was written for this benchmark so it can be committed and
  redistributed without licensing questions. Formats: Markdown, plain text and HTML.
- `queries.jsonl`: 31 questions, mostly paraphrased so that they do not repeat the wording of the
  answer, each judged by one or two evidence passages copied from the corpus with a grade
  (1 relevant, 2 important, 3 essential).
- `results.jsonl`: experiment records appended by `python -m rag_system evaluate ... --output`.

Rules kept by `tests/test_evaluation_experiment.py`:

- every passage occurs in exactly one document;
- passages are shorter than half the smallest chunk size in the recorded results;
- every recorded run (dense with the hashing embedder, BM25, hybrid) reproduces its metrics
  exactly, and each retrieval method has at least one recorded run.

Changing a document or a query changes the corpus or dataset fingerprint, which makes earlier
records incomparable with new ones. Re-record the baselines in the same commit.
