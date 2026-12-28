# ADR 0018: Optional groundedness and relevance, graded by a judge model

- Status: accepted
- Date: 2026-12-28

## Context

ADR 0010 scores answers by their citations and says plainly what that cannot see: a false sentence that
cites the right passage gets full marks. Whether the wording follows from the passages, and whether the
answer is about the question at all, needs a reader. A chat model can be that reader, with errors of its
own.

## Decisions

1. **Opt-in and beside the citation scores.** `evaluate-answers --judge` adds `groundedness` and
   `relevance`. Nothing the judge says changes a citation score, so a run with and without it has the
   same deterministic part.
2. **The code splits the answer into sentences, not the judge.** The judge gets them numbered and must
   return exactly one verdict per number. A judge that skips the awkward sentence, or invents one, is
   noticed. The splitter is a small rule (sentence end, line break); an odd split costs precision in the
   share, never a silent omission.
3. **A sentence is checked against the passages it cites**, or against all passages sent to the model
   when it cites none (or only numbers that do not exist, which `invalid_marker_share` already counts).
   Missing citations are what `uncited` measures; counting them here again would mix the two questions.
4. **One request per answer, and strict JSON.** The reply is accepted bare, in a code fence, or after a
   leading `<think>` block. Anything else leaves the answer *unjudged*: counted, listed, and left out of
   the means. A zero would blame the answer for the judge's failure. There is no second try: at
   temperature 0 the same request mostly gives the same reply.
5. **Declined answers are not judged.** They state nothing, and whether declining was right is already
   split by evidence in the context.
6. **Its own model, on the same server.** `RAG_GENERATION__JUDGE_MODEL` defaults to the chat model so
   that one local model is enough to try it, although a model tends to be lenient with its own answers.
   The judge always runs at temperature 0. A judge on another server can wait until someone needs it.
7. **A judge that is gone ends the run.** Three failed judge requests in a row stop it, as for the chat
   model, and `--resume` asks again for the unjudged answers at the end. `judge_model` is in the report
   and must match to resume.
8. **Page and answer text is untrusted.** The prompt tells the judge to ignore instructions in the
   material. That lowers the risk that a document grades itself; it does not remove it.

## Consequences

- The scores are only as good as the judge and are not comparable across judges. Before they are used to
  choose between configurations, a sample should be checked by hand.
- `--judge` doubles the number of requests, each about as long as the one that produced the answer.
- No real model has judged anything here yet. The tests use scripted verdicts: they show that verdicts
  are requested, validated and counted correctly, not that they are right.
