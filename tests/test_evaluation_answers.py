"""Answer evaluation. Replies are scripted, so these tests check the scoring, not a model."""

from collections.abc import Sequence

import pytest

from rag_system.config import GenerationSettings
from rag_system.evaluation import AnswerReport, EvalQuery, evaluate_answers
from rag_system.generation import (
    INSUFFICIENT_CONTEXT_ANSWER,
    ChatMessage,
    ChatProviderError,
    ChatResponseError,
    ScriptedChatModel,
    ScriptExhaustedError,
)
from rag_system.models import Chunk, Document
from rag_system.storage import MetadataFilter, SearchHit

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

    def __init__(self, script: Sequence[str | Exception]) -> None:
        self.script = list(script)
        self.calls = 0

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        step = self.script[self.calls]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return step


def evaluate(
    dataset: Sequence[EvalQuery], replies: Sequence[str | Exception], *, top_k: int = 3
) -> AnswerReport:
    return evaluate_answers(
        dataset,
        FixedRetriever(),
        FlakyChatModel(replies),
        {document.id: document for document in DOCUMENTS},
        GenerationSettings(top_k=top_k),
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


def test_three_provider_errors_in_a_row_end_the_run() -> None:
    dataset = [LEASE.model_copy(update={"id": str(i)}) for i in range(6)]
    down = [ChatProviderError(f"refused {i}") for i in range(5)]
    with pytest.raises(ChatProviderError, match="refused 2"):
        evaluate(dataset, ["Fine [1].", *down[:3], "Never asked [1]."])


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
