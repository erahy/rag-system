"""The ``evaluate-answers`` command. Replies are scripted; no test talks to a real model."""

import io
import signal
from collections.abc import Sequence
from pathlib import Path

import pytest

from rag_system.cli import (
    EXIT_FAILURES,
    EXIT_INTERRUPTED,
    EXIT_NO_MODEL,
    EXIT_OK,
    EXIT_USAGE,
    main,
)
from rag_system.config import RetrievalMethod
from rag_system.evaluation import AnswerReport, load_records
from rag_system.generation import ChatMessage, ChatModel, ChatProviderError, ChatResponseError

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"
DATASET = CORPUS.parent / "queries.jsonl"


class RepeatingChatModel:
    """Test double: gives the same reply, or raises the same error, on every call."""

    model_name = "repeating-test-double"

    def __init__(self, reply: str | Exception, first: str | Exception | None = None) -> None:
        self.reply = reply
        self.first = first
        self.calls = 0

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        self.calls += 1
        reply = self.first if self.calls == 1 and self.first is not None else self.reply
        if isinstance(reply, Exception):
            raise reply
        return reply


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["evaluate-answers", *argv], out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def use_model(monkeypatch: pytest.MonkeyPatch, model: ChatModel) -> None:
    monkeypatch.setattr("rag_system.cli.build_chat_model", lambda settings: model)


def test_scores_the_whole_benchmark_and_writes_the_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_model(monkeypatch, RepeatingChatModel("See [1]."))
    output = tmp_path / "report.json"

    code, out, err = run(str(CORPUS), str(DATASET), "--top-k", "3", "--output", str(output))

    assert code == EXIT_OK, err
    report = AnswerReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.overall.queries == 31
    assert report.top_k == 3
    # Always citing rank 1 scores the retriever's precision@1, recorded for this benchmark run.
    [bm25] = [
        record
        for record in load_records(CORPUS.parent / "results.jsonl")
        if record.retrieval.method is RetrievalMethod.BM25 and record.chunking.chunk_size == 1000
    ]
    assert report.overall.citation_precision == pytest.approx(bm25.mean["precision@1"])
    assert report.overall.evidence_coverage == pytest.approx(bm25.mean["recall@1"])
    assert report.stopped is None
    assert report.run is not None
    assert (report.run.corpus.sha256, report.run.dataset.sha256, report.run.chunks) == (
        bm25.corpus.sha256,
        bm25.dataset.sha256,
        bm25.chunks,
    )
    assert report.run.retrieval == bm25.retrieval
    assert report.run.embedding is None
    assert "citation_precision" in out
    assert str(CORPUS.resolve().as_posix()) not in output.read_text(encoding="utf-8")


def test_a_failed_query_is_named_and_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    use_model(monkeypatch, RepeatingChatModel("See [1].", first=ChatResponseError("truncated")))
    code, out, _ = run(str(CORPUS), str(DATASET))
    assert code == EXIT_FAILURES
    assert "FAILED broker-needed: ChatResponseError: truncated" in out


def test_unreachable_server_exits_2_after_three_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    model = RepeatingChatModel(ChatProviderError("connection refused"))
    use_model(monkeypatch, model)
    code, out, err = run(str(CORPUS), str(DATASET))
    assert code == EXIT_NO_MODEL
    assert out == ""
    assert "could not reach the chat model server" in err
    assert model.calls == 3


def test_a_server_lost_part_way_still_writes_the_scores_so_far(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = RepeatingChatModel(ChatProviderError("connection refused"), first="See [1].")
    use_model(monkeypatch, model)
    output = tmp_path / "report.json"

    code, out, err = run(
        str(CORPUS), str(DATASET), "--retriever", "hybrid", "--output", str(output)
    )

    assert code == EXIT_FAILURES, "2 would mean that nothing was run"
    assert model.calls == 4
    assert "PARTIAL: stopped after 4 of 31 queries" in out
    assert "could not reach the chat model server" in err
    report = AnswerReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.stopped == "ChatProviderError: connection refused"
    assert (report.overall.cited, report.overall.failed) == (1, 3)
    assert report.run is not None
    assert report.run.embedding is not None
    assert report.run.embedding.model_name.startswith("hashing")


class InterruptedChatModel(RepeatingChatModel):
    """Test double: presses Ctrl+C while it is answering call number ``at``."""

    def __init__(self, at: int) -> None:
        super().__init__("See [1].")
        self.at = at

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        reply = super().complete(messages)
        if self.calls == self.at:
            signal.raise_signal(signal.SIGINT)
        return reply


def test_ctrl_c_still_prints_and_writes_the_scores_so_far(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_model(monkeypatch, InterruptedChatModel(at=3))
    output = tmp_path / "report.json"

    code, out, err = run(str(CORPUS), str(DATASET), "--output", str(output))

    assert (code, err) == (EXIT_INTERRUPTED, "error: interrupted\n")
    assert "PARTIAL: stopped after 2 of 31 queries" in out
    report = AnswerReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.stopped == "interrupted"
    assert (report.overall.queries, report.overall.cited) == (2, 2)


def test_ctrl_c_before_the_first_answer_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_model(monkeypatch, InterruptedChatModel(at=1))
    output = tmp_path / "report.json"
    code, out, err = run(str(CORPUS), str(DATASET), "--output", str(output))
    assert (code, out, err) == (EXIT_INTERRUPTED, "", "error: interrupted\n")
    assert not output.exists()


def test_no_model_configured_exits_2() -> None:
    code, _, err = run(str(CORPUS), str(DATASET))
    assert code == EXIT_NO_MODEL
    assert "RAG_GENERATION__MODEL" in err


def test_bad_dataset_exits_2_before_building_a_model(tmp_path: Path) -> None:
    code, _, err = run(str(CORPUS), str(tmp_path / "missing.jsonl"))
    assert code == EXIT_USAGE
    assert "missing.jsonl" in err
    assert "RAG_GENERATION__MODEL" not in err


def test_an_output_path_that_cannot_be_written_is_refused_before_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = RepeatingChatModel("See [1].")
    use_model(monkeypatch, model)
    code, _, err = run(str(CORPUS), str(DATASET), "--output", str(tmp_path))
    assert code == EXIT_USAGE
    assert "is a directory" in err
    assert model.calls == 0


def test_resume_finishes_an_interrupted_run_in_the_same_report_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_model(monkeypatch, InterruptedChatModel(at=3))
    output = tmp_path / "report.json"
    assert run(str(CORPUS), str(DATASET), "--output", str(output))[0] == EXIT_INTERRUPTED
    model = RepeatingChatModel("See [1].")
    use_model(monkeypatch, model)

    code, out, err = run(
        str(CORPUS), str(DATASET), "--resume", str(output), "--output", str(output)
    )

    assert code == EXIT_OK, err
    assert model.calls == 29
    assert "resumed: the first 2 queries come from an earlier partial run" in out
    report = AnswerReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert (report.stopped, report.resumed_queries, report.overall.queries) == (None, 2, 31)


def test_resume_with_other_settings_is_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_model(monkeypatch, InterruptedChatModel(at=3))
    output = tmp_path / "report.json"
    run(str(CORPUS), str(DATASET), "--output", str(output))
    model = RepeatingChatModel("See [1].")
    use_model(monkeypatch, model)

    code, _, err = run(str(CORPUS), str(DATASET), "--top-k", "3", "--resume", str(output))

    assert code == EXIT_USAGE
    assert "cannot resume from this report: it differs in top_k" in err
    assert model.calls == 0


@pytest.mark.parametrize("content", [None, '{"not": "a report"}'])
def test_a_resume_file_that_is_missing_or_not_a_report_is_a_usage_error(
    tmp_path: Path, content: str | None
) -> None:
    path = tmp_path / "partial.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    code, _, err = run(str(CORPUS), str(DATASET), "--resume", str(path))
    assert code == EXIT_USAGE
    assert f"--resume {path}" in err
    assert "RAG_GENERATION__MODEL" not in err, "checked before the model settings"


GRADED = '{"sentences": [{"number": 1, "supported": true}], "addresses_question": true}'


def test_judge_option_adds_the_judge_scores(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_model(monkeypatch, RepeatingChatModel("See [1]."))
    judge = RepeatingChatModel(GRADED, first="not json")
    monkeypatch.setattr("rag_system.cli.build_judge_model", lambda settings: judge)
    output = tmp_path / "report.json"

    code, out, _ = run(str(CORPUS), str(DATASET), "--judge", "--output", str(output))

    assert code == EXIT_FAILURES, "one answer could not be judged"
    assert "UNJUDGED broker-needed: ChatResponseError: the judge's reply is not JSON" in out
    report = AnswerReport.model_validate_json(output.read_text(encoding="utf-8"))
    assert (report.overall.judged, report.overall.unjudged) == (30, 1)
    assert report.overall.groundedness == 1.0


def test_a_lost_judge_is_named_and_the_scores_are_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    use_model(monkeypatch, RepeatingChatModel("See [1]."))
    judge = RepeatingChatModel(ChatProviderError("connection refused"))
    monkeypatch.setattr("rag_system.cli.build_judge_model", lambda settings: judge)

    code, out, err = run(str(CORPUS), str(DATASET), "--judge")

    assert code == EXIT_FAILURES
    assert "PARTIAL: stopped after 3 of 31 queries" in out
    assert "the judge model's requests keep failing: connection refused" in err
