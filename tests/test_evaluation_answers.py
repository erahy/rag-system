"""Answer evaluation. Replies are scripted, so these tests check the scoring, not a model."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_system.config import ChunkingSettings, GenerationSettings, RetrievalSettings
from rag_system.evaluation import (
    AnswerReport,
    AnswerRun,
    AnswerRunInterrupted,
    AnswerRunStoppedError,
    EvalQuery,
    ResumeMismatchError,
    evaluate_answers,
)
from rag_system.evaluation.experiment import CorpusFingerprint, DatasetFingerprint
from rag_system.generation import (
    INSUFFICIENT_CONTEXT_ANSWER,
    ChatMessage,
    ChatProviderError,
    ChatResponseError,
    ScriptedChatModel,
    ScriptExhaustedError,
)
from rag_system.models import Chunk, Document
from rag_system.storage import MetadataFilter, SearchHit, StorageUnavailableError

TEXTS = (
    "Workers hold a lease on each job.",
    "An expired lease makes the job ready again.",
    "Colours can be changed in the theme file.",
)
DOCUMENTS = [
    Document.create(source=f"/corpus/{i}.txt", text=text, media_type="text/plain")
    for i, text in enumerate(TEXTS)
]


class FixedRetriever:
    """Returns the three documents as chunks, in order, whatever the query."""

    name = "fixed"

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        hits = [
            SearchHit(Chunk.from_span(document, index=0, start=0, end=len(document.text)), 1.0)
            for document in DOCUMENTS
        ]
        return hits[:k]


def query(query_id: str, *passages: str) -> EvalQuery:
    return EvalQuery.model_validate(
        {"id": query_id, "query": f"About {query_id}?", "passages": [{"text": p} for p in passages]}
    )


LEASE = query("lease", "hold a lease", "makes the job ready again")
ABSENT = query("absent", "a sentence no chunk contains")


class FlakyChatModel:
    """Test double: raises the exceptions in ``script`` and returns its strings."""

    model_name = "flaky-test-double"

    def __init__(self, script: Sequence[str | BaseException]) -> None:
        self.script = list(script)
        self.calls = 0

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        step = self.script[self.calls]
        self.calls += 1
        if isinstance(step, BaseException):
            raise step
        return step


def evaluate(
    dataset: Sequence[EvalQuery],
    replies: Sequence[str | BaseException],
    *,
    top_k: int = 3,
    run: AnswerRun | None = None,
    resume_from: AnswerReport | None = None,
    model: "FlakyChatModel | None" = None,
) -> AnswerReport:
    return evaluate_answers(
        dataset,
        FixedRetriever(),
        model or FlakyChatModel(replies),
        {document.id: document for document in DOCUMENTS},
        GenerationSettings(top_k=top_k),
        run=run,
        resume_from=resume_from,
    )


def test_citing_every_evidence_passage_scores_one() -> None:
    [scored] = evaluate([LEASE], ["A lease is held [1] and expires [2]."]).queries
    assert scored.outcome == "cited"
    assert scored.citation_precision == 1.0
    assert scored.evidence_coverage == 1.0
    assert scored.evidence_in_context is True


def test_citing_a_passage_without_evidence_lowers_precision_only() -> None:
    [scored] = evaluate([LEASE], ["Leases [1][2], and colours [3]."]).queries
    assert scored.citation_precision == pytest.approx(2 / 3)
    assert scored.evidence_coverage == 1.0


def test_evidence_in_the_context_but_not_cited_lowers_coverage_only() -> None:
    [scored] = evaluate([LEASE], ["A lease is held [1]."]).queries
    assert scored.citation_precision == 1.0
    assert scored.evidence_coverage == 0.5
    assert scored.context_coverage == 1.0


def test_context_coverage_counts_only_passages_sent_to_the_model() -> None:
    [scored] = evaluate([LEASE], ["A lease is held [1]."], top_k=1).queries
    assert scored.context_coverage == 0.5


def test_invalid_markers_are_a_share_of_the_cited_numbers() -> None:
    [scored] = evaluate([LEASE], ["Leases [1], see [8] and [9]."]).queries
    assert scored.invalid_marker_share == pytest.approx(2 / 3)
    assert scored.citation_precision == 1.0


def test_an_uncited_answer_has_no_precision_and_no_coverage() -> None:
    [scored] = evaluate([LEASE], ["The job becomes ready again."]).queries
    assert scored.outcome == "uncited"
    assert scored.citation_precision is None
    assert scored.invalid_marker_share is None
    assert scored.evidence_coverage == 0.0


def test_only_invalid_markers_is_an_uncited_answer() -> None:
    [scored] = evaluate([LEASE], ["Ready again [9]."]).queries
    assert scored.outcome == "uncited"
    assert scored.invalid_marker_share == 1.0


def test_declining_is_split_by_whether_the_evidence_was_in_the_context() -> None:
    report = evaluate([LEASE, ABSENT], [INSUFFICIENT_CONTEXT_ANSWER] * 2)
    assert [scored.outcome for scored in report.queries] == ["declined", "declined"]
    assert report.evidence_in_context.queries == 1
    assert report.evidence_in_context.declined == 1
    assert report.evidence_missing.queries == 1
    assert report.evidence_missing.declined == 1


def test_group_means_skip_answers_the_metric_is_undefined_for() -> None:
    report = evaluate([LEASE, LEASE.model_copy(update={"id": "b"})], ["One [1][3].", "None."])
    assert report.overall.citation_precision == 0.5
    assert report.overall.evidence_coverage == 0.25
    assert (report.overall.cited, report.overall.uncited) == (1, 1)
    assert report.evidence_missing.queries == 0
    assert report.evidence_missing.evidence_coverage is None


def test_an_unusable_reply_fails_one_query_and_the_run_continues() -> None:
    report = evaluate([LEASE, ABSENT], [ChatResponseError("truncated"), "No [3]."])
    failed, answered = report.queries
    assert failed.outcome == "failed"
    assert failed.error == "ChatResponseError: truncated"
    assert failed.evidence_in_context is None
    assert answered.outcome == "cited"
    assert (report.overall.queries, report.overall.failed) == (2, 1)
    assert report.overall.evidence_coverage == 0.0  # the failed query is not averaged in
    assert report.evidence_in_context.queries + report.evidence_missing.queries == 1


def test_one_timeout_does_not_end_the_run() -> None:
    report = evaluate([LEASE, ABSENT], [ChatProviderError("timed out"), "No [3]."])
    assert [scored.outcome for scored in report.queries] == ["failed", "cited"]


def many(count: int) -> list[EvalQuery]:
    return [LEASE.model_copy(update={"id": str(i)}) for i in range(count)]


def test_three_provider_errors_in_a_row_end_the_run_and_keep_what_was_scored() -> None:
    down = [ChatProviderError(f"refused {i}") for i in range(3)]
    with pytest.raises(AnswerRunStoppedError) as raised:
        evaluate(many(6), ["Fine [1].", *down, "Never asked [1]."])
    assert raised.value.error is down[2]
    report = raised.value.report
    assert report.stopped == "ChatProviderError: refused 2"
    assert [scored.outcome for scored in report.queries] == ["cited", "failed", "failed", "failed"]
    assert report.overall.evidence_coverage == 0.5
    assert "PARTIAL: stopped after 4 queries" in report.summary()


def test_three_provider_errors_before_any_answer_raise_the_error_itself() -> None:
    down = [ChatProviderError(f"refused {i}") for i in range(3)]
    with pytest.raises(ChatProviderError, match="refused 2"):
        evaluate(many(6), down)


def test_ctrl_c_keeps_what_was_scored_and_leaves_the_current_query_out() -> None:
    with pytest.raises(AnswerRunInterrupted) as raised:
        evaluate(many(6), ["Fine [1].", ChatResponseError("cut"), KeyboardInterrupt()])
    report = raised.value.report
    assert report.stopped == "interrupted"
    assert [scored.outcome for scored in report.queries] == ["cited", "failed"]
    assert "PARTIAL: stopped after 2 queries" in report.summary()


def test_ctrl_c_is_still_a_keyboard_interrupt_for_other_callers() -> None:
    with pytest.raises(KeyboardInterrupt):
        evaluate(many(2), ["Fine [1].", KeyboardInterrupt()])


@pytest.mark.parametrize("before", [[], [ChatResponseError("cut")]])
def test_ctrl_c_before_any_scored_answer_has_no_report(before: list[Exception]) -> None:
    with pytest.raises(KeyboardInterrupt) as raised:
        evaluate(many(3), [*before, KeyboardInterrupt()])
    assert not isinstance(raised.value, AnswerRunInterrupted)


class LostStoreRetriever(FixedRetriever):
    """Test double: the store goes away after ``working`` queries."""

    def __init__(self, working: int) -> None:
        self.working = working

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        if self.working == 0:
            raise StorageUnavailableError("connection lost")
        self.working -= 1
        return super().retrieve(query, k, where)


@pytest.mark.parametrize("working", [0, 2])
def test_a_lost_vector_store_ends_the_run_at_once(working: int) -> None:
    with pytest.raises((AnswerRunStoppedError, StorageUnavailableError)) as raised:
        evaluate_answers(
            many(4),
            LostStoreRetriever(working),
            FlakyChatModel(["Fine [1]."] * 4),
            {document.id: document for document in DOCUMENTS},
            GenerationSettings(),
        )
    if working == 0:
        assert isinstance(raised.value, StorageUnavailableError)
    else:
        assert isinstance(raised.value, AnswerRunStoppedError)
        assert raised.value.report.overall.cited == 2
        assert raised.value.report.overall.failed == 0


def described(corpus: str = "c", dataset: str = "d") -> AnswerRun:
    return AnswerRun(
        recorded_at=datetime(2026, 12, 19, tzinfo=UTC),
        rag_system_version="0",
        corpus=CorpusFingerprint(path="corpus", documents=3, sha256=corpus),
        dataset=DatasetFingerprint.of(Path("queries.jsonl"), [LEASE]).model_copy(
            update={"sha256": dataset}
        ),
        chunking=ChunkingSettings(),
        retrieval=RetrievalSettings(),
        chunks=3,
    )


def test_reports_are_comparable_only_on_the_same_corpus_and_dataset() -> None:
    report = evaluate([LEASE], ["A lease [1]."], run=described())
    other_settings = evaluate([LEASE], ["A lease [2]."], top_k=2, run=described())
    assert report.comparable_with(other_settings)
    for run in (described(corpus="x"), described(dataset="x"), None):
        assert not report.comparable_with(evaluate([LEASE], ["A lease [1]."], run=run))


def test_a_partial_report_is_not_comparable() -> None:
    report = evaluate([LEASE], ["A lease [1]."], run=described())
    with pytest.raises(AnswerRunStoppedError) as raised:
        evaluate(many(4), ["Fine [1].", *[ChatProviderError("down")] * 3], run=described())
    assert not report.comparable_with(raised.value.report)
    assert not raised.value.report.comparable_with(report)


def test_provider_errors_for_every_query_raise_instead_of_reporting_nothing() -> None:
    with pytest.raises(ChatProviderError, match="refused"):
        evaluate([LEASE], [ChatProviderError("refused")])


def test_an_exhausted_script_is_a_bug_not_a_failed_answer() -> None:
    with pytest.raises(ScriptExhaustedError):
        evaluate_answers(
            [LEASE],
            FixedRetriever(),
            ScriptedChatModel([]),
            {document.id: document for document in DOCUMENTS},
            GenerationSettings(),
        )


def test_an_empty_dataset_is_rejected() -> None:
    with pytest.raises(ValueError, match="dataset"):
        evaluate([], [])


def test_summary_shows_undefined_means_as_a_dash() -> None:
    summary = evaluate([LEASE], ["A lease [1]."]).summary()
    assert "flaky-test-double" in summary
    lines = {line.split()[0]: line.split()[1:] for line in summary.splitlines()[2:]}
    assert lines["queries"] == ["1", "1", "0"]
    assert lines["evidence_coverage"] == ["0.500", "0.500", "-"]


# --- resuming a partial run --------------------------------------------------------------------


def interrupted(
    dataset: Sequence[EvalQuery], replies: Sequence[str | BaseException]
) -> AnswerReport:
    with pytest.raises(AnswerRunInterrupted) as raised:
        evaluate(dataset, replies, run=described())
    return raised.value.report


def test_resuming_asks_only_the_rest_and_ends_with_a_complete_report() -> None:
    partial = interrupted(many(4), ["Fine [1].", "Fine [2].", KeyboardInterrupt()])
    model = FlakyChatModel(["Fine [1].", "Fine [1]."])

    report = evaluate(many(4), [], run=described(), resume_from=partial, model=model)

    assert model.calls == 2
    assert [scored.query_id for scored in report.queries] == ["0", "1", "2", "3"]
    assert report.queries[:2] == partial.queries
    assert (report.stopped, report.resumed_queries, report.overall.cited) == (None, 2, 4)
    assert "resumed: the first 2 queries come from an earlier partial run" in report.summary()
    assert report.comparable_with(evaluate(many(4), ["Fine [1]."] * 4, run=described()))


def test_failed_answers_at_the_end_of_a_partial_report_are_asked_again() -> None:
    down = [ChatProviderError("down")] * 3
    with pytest.raises(AnswerRunStoppedError) as raised:
        evaluate(many(8), ["Fine [1].", ChatResponseError("cut"), "Fine [1].", *down])
    partial = raised.value.report.model_copy(update={"run": described()})
    model = FlakyChatModel(["Fine [1]."] * 5)

    report = evaluate(many(8), [], run=described(), resume_from=partial, model=model)

    assert model.calls == 5
    assert report.resumed_queries == 3
    assert [scored.outcome for scored in report.queries] == ["cited", "failed"] + ["cited"] * 6, (
        "a failure before the last scored answer is kept"
    )


def test_ctrl_c_in_a_resumed_run_keeps_the_resumed_answers() -> None:
    partial = interrupted(many(5), ["Fine [1].", KeyboardInterrupt()])
    model = FlakyChatModel(["Fine [1].", KeyboardInterrupt()])
    with pytest.raises(AnswerRunInterrupted) as raised:
        evaluate(many(5), [], run=described(), resume_from=partial, model=model)
    report = raised.value.report
    assert (len(report.queries), report.resumed_queries, report.stopped) == (2, 1, "interrupted")


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"run": described(corpus="x")}, "it differs in corpus"),
        ({"run": described(dataset="x")}, "it differs in dataset"),
        ({"top_k": 2}, "it differs in top_k"),
        ({"run": None}, "needs both runs described"),
        ({"dataset": [*many(4)][::-1]}, "not the first queries of the dataset"),
    ],
)
def test_a_partial_report_of_another_run_is_refused_before_any_call(
    change: dict[str, object], problem: str
) -> None:
    partial = interrupted(many(4), ["Fine [1].", KeyboardInterrupt()])
    model = FlakyChatModel([])
    with pytest.raises(ResumeMismatchError, match=problem):
        evaluate(
            change.get("dataset", many(4)),  # type: ignore[arg-type]
            [],
            top_k=change.get("top_k", 3),  # type: ignore[arg-type]
            run=change.get("run", described()),  # type: ignore[arg-type]
            resume_from=partial,
            model=model,
        )
    assert model.calls == 0


def test_a_complete_report_cannot_be_resumed() -> None:
    complete = evaluate(many(2), ["Fine [1]."] * 2, run=described())
    with pytest.raises(ResumeMismatchError, match="complete report"):
        evaluate(many(2), [], run=described(), resume_from=complete)
