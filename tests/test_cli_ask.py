"""The ``ask`` command. No test talks to a real model server."""

import io
import os
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from rag_system.cli import EXIT_FAILURES, EXIT_NO_MODEL, EXIT_OK, EXIT_USAGE, main
from rag_system.config import GenerationSettings
from rag_system.generation import ChatModel, OpenAICompatibleChatModel, ScriptedChatModel
from tests.pdf_builder import build_text_pdf

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"
QUESTION = "What happens to a job when its worker process dies mid-task?"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def closed_port() -> int:
    """A local port with nothing listening on it (bound, then released)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


def use_model(monkeypatch: pytest.MonkeyPatch, model: ChatModel) -> list[GenerationSettings]:
    seen: list[GenerationSettings] = []

    def build(settings: GenerationSettings) -> ChatModel:
        seen.append(settings)
        return model

    monkeypatch.setattr("rag_system.cli.build_chat_model", build)
    return seen


def test_no_model_configured_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    code, out, err = run("ask", str(CORPUS), QUESTION)
    assert code == EXIT_NO_MODEL == 2
    assert out == ""
    assert "RAG_GENERATION__MODEL" in err


def test_unreachable_server_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_GENERATION__MODEL", "llama3.1:8b")
    monkeypatch.setenv("RAG_GENERATION__BASE_URL", f"http://127.0.0.1:{closed_port()}/v1")
    monkeypatch.setenv("RAG_GENERATION__MAX_RETRIES", "0")

    code, out, err = run("ask", str(CORPUS), QUESTION)

    assert code == EXIT_NO_MODEL
    assert out == ""
    assert "could not reach the chat model server" in err
    assert "RAG_GENERATION__BASE_URL" in err


def test_unreachable_server_via_module_has_no_traceback(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("RAG_")}
    env.update(
        RAG_GENERATION__MODEL="llama3.1:8b",
        RAG_GENERATION__BASE_URL=f"http://127.0.0.1:{closed_port()}/v1",
        RAG_GENERATION__MAX_RETRIES="0",
    )
    completed = subprocess.run(
        [sys.executable, "-m", "rag_system", "ask", str(CORPUS), QUESTION],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env=env,
    )
    assert completed.returncode == EXIT_NO_MODEL
    assert "could not reach the chat model server" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_server_error_status_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    model = OpenAICompatibleChatModel(
        model="m",
        base_url="http://chat.test/v1",
        max_retries=0,
        transport=httpx.MockTransport(lambda _: httpx.Response(404, json={"error": "no model"})),
    )
    use_model(monkeypatch, model)

    code, _, err = run("ask", str(CORPUS), QUESTION)

    assert code == EXIT_FAILURES
    assert "HTTP 404" in err
    assert "no model" in err


def test_prints_answer_citations_and_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedChatModel(["The job becomes ready again [3]. See [9]."])
    seen = use_model(monkeypatch, model)

    code, out, err = run(
        "ask", str(CORPUS), QUESTION, "--strategy", "markdown", "--chunk-size", "300",
        "--chunk-overlap", "50", "--top-k", "4", "--context-chars", "5000",
    )  # fmt: skip

    assert code == EXIT_OK, err
    lines = out.splitlines()
    assert lines[0] == "The job becomes ready again [3]. See [9]."
    assert "model: scripted-test-double  retriever: bm25:k1=1.2,b=0.75" in out
    assert any(line.startswith("  [3] overview.md  chars ") for line in lines)
    assert "warning: the answer cites [9], which match no passage (passages are [1]-[4])" in out
    assert "context: 4 passage(s) used, 0 dropped" in out
    assert (seen[0].top_k, seen[0].context_char_budget) == (4, 5000)
    assert str(CORPUS.as_posix()) not in model.calls[0][1].content


def test_filters_limit_the_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedChatModel(["Restart it [1]."])
    use_model(monkeypatch, model)
    chunking = ["--strategy", "markdown", "--chunk-size", "300", "--chunk-overlap", "50"]

    code, out, err = run(
        "ask", str(CORPUS), QUESTION, *chunking, "--filter", "media_type=text/markdown",
        "--filter", "source=troubleshooting.md",
    )  # fmt: skip

    assert code == EXIT_OK, err
    assert "  [1] troubleshooting.md  chars " in out
    prompt = model.calls[0][1].content
    assert prompt.count("source: ") == prompt.count("source: troubleshooting.md") > 1


@pytest.mark.parametrize("value", ["source", "=overview.md", ""])
def test_a_filter_without_a_key_or_value_is_a_usage_error(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        run("ask", str(CORPUS), QUESTION, "--filter", value)
    assert exited.value.code == EXIT_USAGE
    assert "expected KEY=VALUE" in capsys.readouterr().err


def test_uncited_answer_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    use_model(monkeypatch, ScriptedChatModel(["It becomes ready again."]))
    code, out, _ = run("ask", str(CORPUS), QUESTION)
    assert code == EXIT_OK
    assert "warning: the answer has no citations" in out


def test_hybrid_retriever_option(monkeypatch: pytest.MonkeyPatch) -> None:
    use_model(monkeypatch, ScriptedChatModel(["Ready again [1]."]))
    code, out, err = run("ask", str(CORPUS), QUESTION, "--retriever", "hybrid")
    assert code == EXIT_OK, err
    assert "retriever: rrf:k=60,depth=50[dense:hashing" in out


def test_reranker_option_reranks_the_retrieved_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    question = "E2017 in the worker log"
    v2_corpus = CORPUS.parent / "v2" / "corpus"
    chunking = ["--strategy", "markdown", "--chunk-size", "300", "--chunk-overlap", "50"]

    plain = ScriptedChatModel(["Answer [1]."])
    use_model(monkeypatch, plain)
    code, out, err = run("ask", str(v2_corpus), question, *chunking, "--top-k", "3")
    assert code == EXIT_OK, err
    assert "retriever: bm25:k1=1.2,b=0.75" in out

    reranked = ScriptedChatModel(["Answer [1]."])
    use_model(monkeypatch, reranked)
    code, out, err = run(
        "ask", str(v2_corpus), question, *chunking, "--top-k", "3", "--reranker",
        "lexical_coverage", "--rerank-depth", "8",
    )  # fmt: skip
    assert code == EXIT_OK, err
    assert "retriever: rerank:lexical-coverage:idw=2,depth=8[bm25:k1=1.2,b=0.75]" in out
    assert "context: 3 passage(s) used" in out
    # BM25 puts the section heading first; the reranker moves up the chunk that explains the code.
    first_passage = "[1] source: error-codes.md | title: Error code reference\n"
    assert first_passage + "## Lease and worker errors (E2xxx)" in plain.calls[0][1].content
    assert first_passage + "E2017 means another worker" in reranked.calls[0][1].content


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["  "], "question must not be empty"),
        ([QUESTION, "--rerank-depth", "5"], "--rerank-depth needs --reranker"),
        ([QUESTION, "--reranker", "lexical_coverage", "--rerank-depth", "0"], "invalid settings"),
        ([QUESTION, "--top-k", "0"], "invalid settings"),
        ([QUESTION, "--filter", "title=a", "--filter", "title=b"], "names the same key twice"),
        ([QUESTION, "--context-chars", "0"], "invalid settings"),
    ],
)
def test_usage_errors(monkeypatch: pytest.MonkeyPatch, argv: Sequence[str], message: str) -> None:
    use_model(monkeypatch, ScriptedChatModel(["unused"]))
    code, _, err = run("ask", str(CORPUS), *argv)
    assert code == EXIT_USAGE
    assert message in err


def test_missing_corpus_is_a_usage_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_model(monkeypatch, ScriptedChatModel(["unused"]))
    code, _, err = run("ask", str(tmp_path / "missing"), QUESTION)
    assert code == EXIT_USAGE
    assert "is not a directory" in err


def test_answer_survives_a_stream_that_cannot_encode_it(monkeypatch: pytest.MonkeyPatch) -> None:
    use_model(monkeypatch, ScriptedChatModel(["Wait \u2265 5 s [1]."]))
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252")
    code = main(["ask", str(CORPUS), QUESTION], out=out, err=io.StringIO())
    out.flush()
    assert code == EXIT_OK
    assert raw.getvalue().startswith(b"Wait \\u2265 5 s [1].")


def test_a_pdf_citation_names_its_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "manual.pdf").write_bytes(
        build_text_pdf(["Installation needs Python.", "Workers poll the queue every second."])
    )
    model = ScriptedChatModel(["Every second [1]."])
    use_model(monkeypatch, model)

    code, out, err = run(
        "ask", str(tmp_path), "How often do workers poll the queue?", "--chunk-size", "40",
        "--chunk-overlap", "0",
    )  # fmt: skip

    assert code == EXIT_OK, err
    assert "  [1] manual.pdf  page 2  chars 28-64  chunk " in out
    assert "[1] source: manual.pdf | page 2\n" in model.calls[0][1].content
