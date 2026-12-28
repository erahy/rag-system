"""Score generated answers by their citations and, optionally, with a judge model.

Every dataset query is answered once and its citations are compared with the query's judged
evidence passages. This measures whether an answer points at the right passages, not whether its
wording is correct: a wrong sentence citing the right passage scores full marks. With a ``judge``,
each answer that states something is also graded for groundedness and relevance (see
:mod:`rag_system.evaluation.judging`); those scores stand beside the citation scores and never
change them.

A report can carry an :class:`AnswerRun` (corpus and dataset fingerprints and the retrieval setup),
so two reports can be checked for comparability before their scores are compared. A run stopped by
a server that went away raises :class:`AnswerRunStoppedError` with the report of what was scored,
and one stopped with Ctrl+C raises :class:`AnswerRunInterrupted` with the same. Such a partial
report can be passed back as ``resume_from`` to finish the dataset without asking its queries again.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_system.config import (
    ChunkingSettings,
    GenerationSettings,
    RerankingSettings,
    RetrievalSettings,
)
from rag_system.embeddings import EmbeddingError
from rag_system.evaluation.dataset import EvalQuery
from rag_system.evaluation.experiment import (
    CorpusFingerprint,
    DatasetFingerprint,
    EmbeddingDescription,
)
from rag_system.evaluation.judging import AnswerJudgement, judge_answer
from rag_system.generation import (
    Answer,
    ChatModel,
    ChatProviderError,
    ChatResponseError,
    generate_answer,
)
from rag_system.models import Document
from rag_system.reranking import RerankingError
from rag_system.retrieval.base import Retriever
from rag_system.storage import StorageError

MAX_CONSECUTIVE_PROVIDER_ERRORS = 3
"""Provider errors in a row that end a run: the server is down, not slow on one question."""

type AnswerRunError = ChatProviderError | EmbeddingError | RerankingError | StorageError
"""What can end a run before its last query."""


class JudgeUnavailableError(ChatProviderError):
    """The judge's server failed ``MAX_CONSECUTIVE_PROVIDER_ERRORS`` times in a row."""


Outcome = Literal["cited", "uncited", "declined", "failed"]

_MEANS = ("citation_precision", "evidence_coverage", "context_coverage", "invalid_marker_share")
_JUDGED = ("judged", "unjudged", "groundedness", "relevance")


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
    judgement: AnswerJudgement | None = Field(
        default=None,
        description="The judge model's scores; None when the answer was not sent to a judge "
        "(no judge in this run, or a declined or failed answer).",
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
    judged: int = 0
    unjudged: int = Field(
        default=0, description="Sent to the judge without a usable verdict; not in the means."
    )
    groundedness: float | None = Field(
        default=None, description="Mean share of supported sentences over the judged answers."
    )
    relevance: float | None = Field(
        default=None, description="Share of the judged answers that address the question."
    )


class AnswerRun(BaseModel):
    """What a report was measured on. No URLs, keys or absolute paths, so it can be committed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    recorded_at: datetime
    rag_system_version: str
    corpus: CorpusFingerprint
    dataset: DatasetFingerprint
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    reranking: RerankingSettings | None = Field(
        default=None, description="None when the retriever's results were not reranked."
    )
    embedding: EmbeddingDescription | None = Field(
        default=None, description="None when the retriever uses no embeddings (BM25)."
    )
    chunks: int


class AnswerReport(BaseModel):
    """Scores for a dataset. Failed queries are counted in ``overall`` only, because the context
    they would have been given is unknown."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: AnswerRun | None = Field(
        default=None, description="None when the caller did not describe the run."
    )
    stopped: str | None = Field(
        default=None,
        description="What ended the run early: an error, or ``interrupted``; ``queries`` then "
        "covers only the first part of the dataset. None for a complete run.",
    )
    resumed_queries: int = Field(
        default=0,
        ge=0,
        description="How many of the first ``queries`` were taken from an earlier partial report "
        "instead of being asked in this run.",
    )
    model: str
    judge_model: str | None = Field(
        default=None, description="The model that judged the answers; None without a judge."
    )
    retriever: str
    top_k: int
    context_char_budget: int
    temperature: float
    overall: AnswerGroup
    evidence_in_context: AnswerGroup
    evidence_missing: AnswerGroup
    queries: tuple[AnswerEvaluation, ...]

    def comparable_with(self, other: "AnswerReport") -> bool:
        """Both runs are complete and used the same corpus and dataset content.

        Models and settings may differ: they are what a comparison is about. Groundedness and
        relevance also depend on ``judge_model``; compare them only when it is the same.
        """
        return (
            self.run is not None
            and other.run is not None
            and self.stopped is None
            and other.stopped is None
            and self.run.corpus.sha256 == other.run.corpus.sha256
            and self.run.dataset.sha256 == other.run.dataset.sha256
        )

    def summary(self) -> str:
        """A fixed-width table: one row per count or mean, one column per group."""
        groups = (self.overall, self.evidence_in_context, self.evidence_missing)
        lines = [
            f"{self.model}  {self.retriever}  top_k={self.top_k} "
            f"context_chars={self.context_char_budget}",
            f"  {'':<22}{'all':>10}{'in context':>12}{'missing':>10}",
        ]
        names = ("queries", "cited", "uncited", "declined", "failed", *_MEANS)
        for name in names if self.judge_model is None else (*names, *_JUDGED):
            first, second, third = (_cell(getattr(group, name)) for group in groups)
            lines.append(f"  {name:<22}{first:>10}{second:>12}{third:>10}")
        if self.judge_model is not None:
            lines.append(f"  judged by {self.judge_model}")
        if self.resumed_queries:
            lines.append(
                f"  resumed: the first {self.resumed_queries} queries come from an earlier "
                "partial run"
            )
        if self.stopped is not None:
            total = "" if self.run is None else f" of {self.run.dataset.queries}"
            lines.append(
                f"  PARTIAL: stopped after {len(self.queries)}{total} queries; "
                "not a score for the dataset"
            )
        return "\n".join(lines)


class AnswerRunStoppedError(Exception):
    """A run ended before the last query, after at least one answer was scored.

    ``report`` holds what was scored, with ``stopped`` set; ``error`` is the error that ended it.
    """

    def __init__(self, report: AnswerReport, error: AnswerRunError) -> None:
        super().__init__(f"stopped after {len(report.queries)} queries: {error}")
        self.report = report
        self.error = error


class ResumeMismatchError(ValueError):
    """A partial report cannot be resumed with this dataset, corpus, model or settings."""


class AnswerRunInterrupted(KeyboardInterrupt):
    """Ctrl+C after at least one answer was scored; ``report`` holds what was scored.

    Still a ``KeyboardInterrupt``, so a caller that does not know this class stops as usual.
    """

    def __init__(self, report: AnswerReport) -> None:
        super().__init__(f"interrupted after {len(report.queries)} queries")
        self.report = report


def evaluate_answers(
    dataset: Sequence[EvalQuery],
    retriever: Retriever,
    chat_model: ChatModel,
    documents: Mapping[str, Document],
    settings: GenerationSettings,
    *,
    judge: ChatModel | None = None,
    source_root: Path | None = None,
    run: AnswerRun | None = None,
    resume_from: AnswerReport | None = None,
) -> AnswerReport:
    """Answer and score every query, in order.

    With ``resume_from``, a partial report of the same corpus, dataset, model and settings (see
    :func:`resume_problem`), its answers are kept and only the rest of the dataset is asked.
    Failed and unjudged answers at its end are asked again: they are usually what stopped it.

    With ``judge``, every answer that is not declined is graded by it. A failed or unusable
    judgement leaves the answer scored but unjudged and the run goes on.

    A query whose request fails or whose reply is unusable is recorded as ``failed`` and the run
    goes on, so one timeout does not waste a long run. ``MAX_CONSECUTIVE_PROVIDER_ERRORS`` provider
    errors in a row (from the chat model or from the judge), or any embedding, reranking or storage
    error, end it. ``run`` is copied into the report.

    Raises:
        ValueError: ``dataset`` is empty.
        ResumeMismatchError: ``resume_from`` does not belong to this run.
        AnswerRunStoppedError: such an error ended the run after at least one scored answer.
        AnswerRunInterrupted: Ctrl+C after at least one scored answer; the query in progress is
            left out. Before that, the plain ``KeyboardInterrupt`` goes through.
        ChatProviderError, EmbeddingError, RerankingError, StorageError: the same, when no answer
            had been scored; also when every request of a short dataset failed.
    """
    if not dataset:
        raise ValueError("dataset must not be empty")
    evaluations: list[AnswerEvaluation] = []
    judge_model = None if judge is None else judge.model_name
    if resume_from is not None:
        problem = resume_problem(
            resume_from,
            dataset,
            run=run,
            model=chat_model.model_name,
            judge_model=judge_model,
            retriever=retriever.name,
            settings=settings,
        )
        if problem is not None:
            raise ResumeMismatchError(f"cannot resume from this report: {problem}")
        evaluations = list(resume_from.queries)
        while evaluations and _ask_again(evaluations[-1]):
            evaluations.pop()
    resumed = len(evaluations)
    remaining = dataset[resumed:]

    def report(stopped: str | None = None) -> AnswerReport:
        return AnswerReport(
            run=run,
            stopped=stopped,
            model=chat_model.model_name,
            judge_model=judge_model,
            retriever=retriever.name,
            top_k=settings.top_k,
            context_char_budget=settings.context_char_budget,
            temperature=settings.temperature,
            resumed_queries=resumed,
            overall=_group(evaluations, lambda _: True),
            evidence_in_context=_group(evaluations, lambda e: e.evidence_in_context is True),
            evidence_missing=_group(evaluations, lambda e: e.evidence_in_context is False),
            queries=tuple(evaluations),
        )

    def scored_any() -> bool:
        return any(evaluation.outcome != "failed" for evaluation in evaluations)

    provider_errors = judge_errors = 0
    for query in remaining:
        try:
            answer = generate_answer(
                query.query, retriever, chat_model, documents, settings, source_root=source_root
            )
            evaluation = score_answer(query, answer)
            judge_error: ChatProviderError | None = None
            if judge is not None and not answer.declined:
                judgement, judge_error = _judge(answer, judge)
                evaluation = evaluation.model_copy(update={"judgement": judgement})
                judge_errors = 0 if judge_error is None else judge_errors + 1
        except ChatProviderError as error:
            provider_errors += 1
            evaluations.append(_failed(query, error))
            if provider_errors in (MAX_CONSECUTIVE_PROVIDER_ERRORS, len(remaining)):
                if scored_any():
                    raise AnswerRunStoppedError(report(_describe(error)), error) from error
                raise
        except ChatResponseError as error:
            provider_errors = 0
            evaluations.append(_failed(query, error))
        except (EmbeddingError, RerankingError, StorageError) as error:
            if scored_any():
                raise AnswerRunStoppedError(report(_describe(error)), error) from error
            raise
        except KeyboardInterrupt:
            if scored_any():
                raise AnswerRunInterrupted(report("interrupted")) from None
            raise
        else:
            provider_errors = 0
            evaluations.append(evaluation)
            if judge_error is not None and judge_errors == MAX_CONSECUTIVE_PROVIDER_ERRORS:
                gone = JudgeUnavailableError(str(judge_error), status_code=judge_error.status_code)
                raise AnswerRunStoppedError(report(_describe(gone)), gone) from judge_error
    return report()


def resume_problem(
    partial: AnswerReport,
    dataset: Sequence[EvalQuery],
    *,
    run: AnswerRun | None,
    model: str,
    retriever: str,
    settings: GenerationSettings,
    judge_model: str | None = None,
) -> str | None:
    """Why ``partial`` cannot be continued by this run; None when it can.

    Answers are only mixed when everything that shapes them is the same: corpus and dataset
    content, chunking, retrieval, reranking, embeddings, model, judge, retriever and generation
    settings.
    The time of the run and the package version may differ.
    """
    if partial.stopped is None:
        return "it is a complete report, not a partial one"
    if partial.run is None or run is None:
        return "a resumed run needs both runs described (corpus and dataset fingerprints)"
    mismatches = [
        name
        for name, before, now in (
            ("corpus", partial.run.corpus.sha256, run.corpus.sha256),
            ("dataset", partial.run.dataset.sha256, run.dataset.sha256),
            ("chunking", partial.run.chunking, run.chunking),
            ("retrieval", partial.run.retrieval, run.retrieval),
            ("reranking", partial.run.reranking, run.reranking),
            ("embedding", partial.run.embedding, run.embedding),
            ("model", partial.model, model),
            ("judge", partial.judge_model, judge_model),
            ("retriever", partial.retriever, retriever),
            ("top_k", partial.top_k, settings.top_k),
            ("context_char_budget", partial.context_char_budget, settings.context_char_budget),
            ("temperature", partial.temperature, settings.temperature),
        )
        if before != now
    ]
    if mismatches:
        return "it differs in " + ", ".join(mismatches)
    scored = [evaluation.query_id for evaluation in partial.queries]
    if scored != [query.id for query in dataset[: len(scored)]]:
        return "its queries are not the first queries of the dataset, in order"
    return None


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


def _judge(answer: Answer, judge: ChatModel) -> tuple[AnswerJudgement, ChatProviderError | None]:
    """The judgement, unjudged if the request or reply failed, and the server's error if any."""
    try:
        return judge_answer(answer, judge), None
    except ChatProviderError as error:
        return AnswerJudgement(error=_describe(error)), error
    except ChatResponseError as error:
        return AnswerJudgement(error=_describe(error)), None


def _unjudged(evaluation: AnswerEvaluation) -> bool:
    return evaluation.judgement is not None and evaluation.judgement.error is not None


def _ask_again(evaluation: AnswerEvaluation) -> bool:
    return evaluation.outcome == "failed" or _unjudged(evaluation)


def _failed(query: EvalQuery, error: Exception) -> AnswerEvaluation:
    return AnswerEvaluation(
        query_id=query.id, outcome="failed", answer=None, error=_describe(error)
    )


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _group(
    evaluations: Sequence[AnswerEvaluation], member: Callable[[AnswerEvaluation], bool]
) -> AnswerGroup:
    members = [evaluation for evaluation in evaluations if member(evaluation)]
    outcomes = [evaluation.outcome for evaluation in members]

    judgements = [evaluation.judgement for evaluation in members if evaluation.judgement]

    def mean(name: str, scored: Sequence[BaseModel] = members) -> float | None:
        values = [getattr(item, name) for item in scored]
        defined = [value for value in values if value is not None]
        return fmean(defined) if defined else None

    unjudged = sum(map(_unjudged, members))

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
        judged=len(judgements) - unjudged,
        unjudged=unjudged,
        groundedness=mean("groundedness", judgements),
        relevance=mean("relevant", judgements),
    )


def _cell(value: int | float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if isinstance(value, float) else str(value)
