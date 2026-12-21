# ADR 0015: Answer reports say what they measured and survive a lost server

- Status: accepted
- Date: 2026-12-19
- Amends: ADR 0010
- Amended: 2026-12-20 (decision 6: Ctrl+C)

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
6. **Ctrl+C keeps the report too** (2026-12-20). `evaluate_answers` raises `AnswerRunInterrupted` with the
   partial report, whose `stopped` is `interrupted`. It is a `KeyboardInterrupt`, not an
   `AnswerRunStoppedError`: code that catches `Exception` around an evaluation must not swallow an
   interrupt. The query in progress is left out rather than counted as failed. The command prints and
   writes the report and exits 130, the shell convention; the other commands now exit the same way
   instead of with a traceback, except `serve`, whose shutdown uvicorn handles.
7. **A partial report can be resumed** (2026-12-21). `evaluate_answers(resume_from=...)` and
   `evaluate-answers --resume REPORT` keep its answers and ask only the rest of the dataset. Answers
   are mixed only when everything that shapes them is equal: corpus and dataset hashes, chunking,
   retrieval, reranking, embedding, model, retriever, `top_k`, context budget and temperature, and the
   partial report's queries are the first ones of the dataset, in order. Anything else is a
   `ResumeMismatchError` (exit 2) before the first call. Failed answers at the end of the partial report
   are dropped and asked again, since they are usually what stopped it; earlier failures stay, as they
   would in an uninterrupted run. The report records `resumed_queries`, and a resumed complete report is
   comparable like any other.

## Consequences

- A resumed report can mix answers from two sessions of the same model server; if the server's model
  was replaced under the same name in between, nothing detects it. (Before 2026-12-21 a partial report
  could not be resumed at all.)
- `stopped` and the error of a failed query are the exception's text, which can name a host.
- Only SIGINT is handled; a killed process still loses its answers.
- All of this is tested with scripted replies; no real model has produced a report.
