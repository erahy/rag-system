# ADR 0015: Answer reports say what they measured and survive a lost server

- Status: accepted
- Date: 2026-12-19
- Amends: ADR 0010

## Context

ADR 0010 left two gaps that matter as soon as a real model is run. A report named the model and the
retriever but not the corpus, dataset, chunking or embedding model, so two reports could not be
compared safely. And a server that went away after an hour of local inference took every answer with
it, because the run raised instead of returning.

## Decisions

1. **The report carries an `AnswerRun`** with the same corpus and dataset fingerprints as
   `ExperimentRecord`, plus chunking, retrieval, reranking and embedding settings, chunk count,
   package version and time. It holds no URL, key or absolute path. It is optional, because
   `evaluate_answers` takes any retriever and cannot know how it was built; the command always sets it.
2. **`comparable_with` looks at content, not at settings.** Different models, retrievers or chunk
   sizes are what a comparison is for. A report without a description, or a partial one, is comparable
   with nothing.
3. **A stopped run raises `AnswerRunStoppedError` with the partial report.** Returning it like a
   complete one would let a caller publish a mean over the first part of the dataset by accident. If
   nothing had been scored, the original error is raised as before.
4. **Embedding, reranking and storage errors stop the run at once**, with the same partial report.
   They come from the retrieval side, where the clients have already retried and where the next query
   would meet the same problem.
5. **A partial run exits 1.** Exit code 2 keeps its meaning that nothing was measured.

## Consequences

- A partial report cannot be resumed: the run starts again from the first query.
- `stopped` and the error of a failed query are the exception's text, which can name a host.
- An interrupted run (Ctrl+C) still loses its answers.
- All of this is tested with scripted replies; no real model has produced a report.
