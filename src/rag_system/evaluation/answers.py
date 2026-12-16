"""Score generated answers by their citations, without a judge model.

Every dataset query is answered once and its citations are compared with the query's judged
evidence passages. This measures whether an answer points at the right passages, not whether its
wording is correct: a wrong sentence citing the right passage scores full marks.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_system.config import GenerationSettings
from rag_system.evaluation.dataset import EvalQuery
from rag_system.generation import (
    Answer,
    ChatModel,
    ChatProviderError,
    ChatResponseError,
    generate_answer,
)
from rag_system.models import Document
from rag_system.retrieval.base import Retriever

MAX_CONSECUTIVE_PROVIDER_ERRORS = 3
"""Provider errors in a row that end a run: the server is down, not slow on one question."""

Outcome = Literal["cited", "uncited", "declined", "failed"]

_MEANS = ("citation_precision", "evidence_coverage", "context_coverage", "invalid_marker_share")


class AnswerEvaluation(BaseModel):
    """One scored answer. A metric is ``None`` where it is undefined, never a made-up zero."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    query_id: str
    outcome: Outcome
    answer: str | None = Field(description="The answer text; None when generation failed.")
    error: str | None = Field(default=None, description="Why generation failed.")
    evidence_in_context: bool | None = Field(
        default=None,
        description="Whether any judged passage was sent to the model. False is a retrieval miss "
        "(or a cut by the context budget), where declining is the right answer.",
    )
    context_coverage: float | None = Field(
        default=None, description="Judged passages sent to the model / judged passages."
    )
    citation_precision: float | None = Field(
        default=None,
        description="Cited passages containing judged evidence / cited passages; None without "
        "a valid citation. Evidence the dataset does not list counts against it.",
    )
    evidence_coverage: float | None = Field(
        default=None, description="Judged passages inside cited passages / judged passages."
    )
    invalid_marker_share: float | None = Field(
        default=None,
        description="Cited numbers naming no passage / cited numbers; None without any marker.",
    )


class AnswerGroup(BaseModel):
    """Outcome counts and metric means; a mean covers only the answers that define the metric."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    queries: int
    cited: int
    uncited: int
    declined: int
    failed: int
    citation_precision: float | None
    evidence_coverage: float | None
    context_coverage: float | None
    invalid_marker_share: float | None


class AnswerReport(BaseModel):
    """Scores for a whole dataset. Failed queries are counted in ``overall`` only, because the
    context they would have been given is unknown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    retriever: str
    top_k: int
    context_char_budget: int
    temperature: float
    overall: AnswerGroup
    evidence_in_context: AnswerGroup
    evidence_missing: AnswerGroup
    queries: tuple[AnswerEvaluation, ...]

    def summary(self) -> str:
        """A fixed-width table: one row per count or mean, one column per group."""
        groups = (self.overall, self.evidence_in_context, self.evidence_missing)
        lines = [
            f"{self.model}  {self.retriever}  top_k={self.top_k} "
            f"context_chars={self.context_char_budget}",
            f"  {'':<22}{'all':>10}{'in context':>12}{'missing':>10}",
        ]
        for name in ("queries", "cited", "uncited", "declined", "failed", *_MEANS):
            first, second, third = (_cell(getattr(group, name)) for group in groups)
            lines.append(f"  {name:<22}{first:>10}{second:>12}{third:>10}")
        return "\n".join(lines)


def evaluate_answers(
    dataset: Sequence[EvalQuery],
    retriever: Retriever,
    chat_model: ChatModel,
    documents: Mapping[str, Document],
    settings: GenerationSettings,
    *,
    source_root: Path | None = None,
) -> AnswerReport:
    """Answer and score every query, in order.

    A query whose request fails or whose reply is unusable is recorded as ``failed`` and the run
    goes on, so one timeout does not waste a long run.

    Raises:
        ValueError: ``dataset`` is empty.
        ChatProviderError: the last of ``MAX_CONSECUTIVE_PROVIDER_ERRORS`` provider errors in a
            row, or of a run in which every request failed that way.
    """
    if not dataset:
        raise ValueError("dataset must not be empty")
    evaluations: list[AnswerEvaluation] = []
    provider_errors = 0
    for query in dataset:
        try:
            answer = generate_answer(
                query.query, retriever, chat_model, documents, settings, source_root=source_root
            )
        except ChatProviderError as error:
            provider_errors += 1
            if provider_errors in (MAX_CONSECUTIVE_PROVIDER_ERRORS, len(dataset)):
                raise
            evaluations.append(_failed(query, error))
        except ChatResponseError as error:
            provider_errors = 0
            evaluations.append(_failed(query, error))
        else:
            provider_errors = 0
            evaluations.append(score_answer(query, answer))
    return AnswerReport(
        model=chat_model.model_name,
        retriever=retriever.name,
        top_k=settings.top_k,
        context_char_budget=settings.context_char_budget,
        temperature=settings.temperature,
        overall=_group(evaluations, lambda _: True),
        evidence_in_context=_group(evaluations, lambda e: e.evidence_in_context is True),
        evidence_missing=_group(evaluations, lambda e: e.evidence_in_context is False),
        queries=tuple(evaluations),
    )


def score_answer(query: EvalQuery, answer: Answer) -> AnswerEvaluation:
    """Compare one answer's citations with the query's judged passages."""
    evidence = {passage.rank: query.targets_in(passage.chunk) for passage in answer.context}
    cited = [evidence[citation.number] for citation in answer.citations]
    judged = len(query.passages)
    in_context = len(frozenset().union(*evidence.values()))
    markers = len(answer.citations) + len(answer.invalid_markers)
    outcome: Outcome = "cited"
    if answer.declined:
        outcome = "declined"
    elif answer.uncited:
        outcome = "uncited"
    return AnswerEvaluation(
        query_id=query.id,
        outcome=outcome,
        answer=answer.text,
        evidence_in_context=in_context > 0,
        context_coverage=in_context / judged,
        citation_precision=sum(map(bool, cited)) / len(cited) if cited else None,
        evidence_coverage=len(frozenset().union(*cited)) / judged,
        invalid_marker_share=len(answer.invalid_markers) / markers if markers else None,
    )


def _failed(query: EvalQuery, error: Exception) -> AnswerEvaluation:
    return AnswerEvaluation(
        query_id=query.id, outcome="failed", answer=None, error=f"{type(error).__name__}: {error}"
    )


def _group(
    evaluations: Sequence[AnswerEvaluation], member: Callable[[AnswerEvaluation], bool]
) -> AnswerGroup:
    members = [evaluation for evaluation in evaluations if member(evaluation)]
    outcomes = [evaluation.outcome for evaluation in members]

    def mean(name: str) -> float | None:
        values = [getattr(evaluation, name) for evaluation in members]
        defined = [value for value in values if value is not None]
        return fmean(defined) if defined else None

    return AnswerGroup(
        queries=len(members),
        cited=outcomes.count("cited"),
        uncited=outcomes.count("uncited"),
        declined=outcomes.count("declined"),
        failed=outcomes.count("failed"),
        citation_precision=mean("citation_precision"),
        evidence_coverage=mean("evidence_coverage"),
        context_coverage=mean("context_coverage"),
        invalid_marker_share=mean("invalid_marker_share"),
    )


def _cell(value: int | float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)
