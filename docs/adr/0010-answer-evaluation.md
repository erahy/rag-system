# ADR 0010: Answer evaluation by citations, without a judge model

- Status: accepted
- Date: 2026-12-16

## Context

Retrieval is measured on judged queries, but generated answers were not measured at all. The usual
tool, a second model grading groundedness and relevance, needs a model server, adds its own errors
and changes when the judge changes. The Driftwood queries already list the evidence passages an
answer needs, and every answer already maps its `[n]` markers to exact chunks.

## Decisions

### 1. Score the citations against the judged evidence

Per answer: citation precision (cited passages that contain judged evidence / cited passages),
evidence coverage (judged passages inside cited passages / judged passages) and the share of cited
numbers that name no passage. These are deterministic for a given answer and need no second model.

They say whether an answer points at the right passages, not whether its sentences are true. Wording,
groundedness and relevance still need a judge model or a person. Citation precision is also a lower
bound: the dataset lists the evidence its author judged, and another passage may support the answer.

### 2. Split every score by whether the evidence reached the model

"Declined" is a failure when the evidence was in the context and the right answer when it was not.
One overall mean would mix retrieval misses with generation failures, so the report has three
columns: all queries, evidence in the context, and evidence missing. Context coverage is reported
next to evidence coverage as the ceiling retrieval set.

### 3. Undefined is `None`, not zero

An answer without citations has no precision. It is counted as `uncited` and left out of that mean;
its evidence coverage is a real zero. Means therefore have to be read together with the counts.

### 4. One bad reply fails one query; three provider errors in a row end the run

A local model can take minutes per question, and one timeout should not waste the run, so failures
are recorded per query and excluded from the means. Three consecutive provider errors mean the
server is gone, and the run stops instead of retrying through the rest of the dataset. A run in
which every request failed raises too. `evaluate-answers` exits 1 when any query failed.

### 5. No recorded results yet

Every run so far used scripted replies, which say nothing about answer quality. No results row is
committed until a real model has produced one.

## Consequences

- The scoring is checked against an independent number: a double that always cites `[1]` must score
  exactly the recorded precision@1 and recall@1 of the same BM25 configuration, and does.
- The report holds the model name, retriever and generation settings, but not yet the corpus and
  dataset fingerprints that retrieval records have. Those are needed before results are compared
  across versions of a benchmark.
- A run that stops on provider errors loses the answers it already had.

The last two points were changed by ADR 0015 on 2026-12-19. ADR 0018 (2026-12-28) adds the optional judge
model this record left out; the scores described here are unchanged by it.
