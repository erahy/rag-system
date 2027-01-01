"""The ``serve`` command: usage errors, and one real server process driven over HTTP."""

import io
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_system.cli import EXIT_FAILURES, EXIT_USAGE, main
from tests.served_process import environment_without_rag_settings, free_port, serving

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["serve", *argv], out=out, err=err)
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--port", "0"], "--port must be between"),
        (["--port", "70000"], "--port must be between"),
        (["--rerank-depth", "5"], "--rerank-depth needs --reranker"),
        (["--chunk-size", "0"], "invalid settings"),
    ],
)
def test_usage_errors(argv: list[str], message: str) -> None:
    code, out, err = run(str(CORPUS), *argv)
    assert (code, out) == (EXIT_USAGE, "")
    assert message in err


def test_missing_corpus_is_a_usage_error(tmp_path: Path) -> None:
    code, _, err = run(str(tmp_path / "missing"))
    assert code == EXIT_USAGE
    assert "is not a directory" in err


def test_corpus_without_loadable_files_reports_each_file(tmp_path: Path) -> None:
    (tmp_path / "data.xyz").write_text("text", encoding="utf-8")
    code, _, err = run(str(tmp_path))
    assert code == EXIT_USAGE
    assert "warning: skipped" in err
    assert "data.xyz" in err
    assert "contains no loadable documents" in err


def test_embedding_failure_while_indexing_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDINGS__PROVIDER", "openai_compatible")
    monkeypatch.setenv("RAG_EMBEDDINGS__MODEL", "m")
    monkeypatch.setenv("RAG_EMBEDDINGS__BASE_URL", f"http://127.0.0.1:{free_port()}/v1")
    monkeypatch.setenv("RAG_EMBEDDINGS__MAX_RETRIES", "0")
    code, _, err = run(str(CORPUS), "--retriever", "dense")
    assert code == EXIT_FAILURES
    assert "embedding failed" in err


def test_served_process_answers_over_http_and_logs_json(tmp_path: Path) -> None:
    log_path = tmp_path / "stderr.log"
    with serving(str(CORPUS), cwd=tmp_path, log_path=log_path) as client:
        health = client.get("/health")
        search = client.post(
            "/search", json={"query": "worker lease"}, headers={"X-Request-ID": "e2e-1"}
        )
        ask = client.post("/ask", json={"question": "worker lease"})
        metrics = client.get("/metrics")

    assert health.json()["documents"] == 7
    assert search.status_code == 200
    assert search.json()["hits"]
    assert ask.status_code == 503
    assert (
        'rag_http_request_duration_seconds_count{method="POST",route="/ask",status="503"} 1'
    ) in metrics.text.splitlines()

    warning, *lines = log_path.read_text(encoding="utf-8").splitlines()
    assert warning.startswith("warning: RAG_GENERATION__MODEL is not set")
    entries = [json.loads(line) for line in lines]
    (logged,) = [entry for entry in entries if entry.get("request_id") == "e2e-1"]
    assert (logged["message"], logged["path"], logged["status"]) == ("request", "/search", 200)
    assert logged["hits"] == 5


def test_served_process_refuses_bodies_over_the_configured_limit(tmp_path: Path) -> None:
    log_path = tmp_path / "stderr.log"
    env = environment_without_rag_settings(RAG_API__MAX_BODY_BYTES="2048")
    body = json.dumps({"query": "worker lease"}).encode().ljust(2049)

    def chunks() -> Iterator[bytes]:
        yield body[:1024]
        yield body[1024:]

    headers = {"Content-Type": "application/json"}
    with serving(str(CORPUS), cwd=tmp_path, log_path=log_path, env=env) as client:
        declared = client.post("/search", content=body, headers=headers)
        chunked = client.post("/search", content=chunks(), headers=headers)
        accepted = client.post("/search", content=body[:2048], headers=headers)

    assert "Content-Length" not in chunked.request.headers
    for refused in (declared, chunked):
        assert refused.status_code == 413
        assert refused.json()["error"]["type"] == "request_too_large"
    assert accepted.status_code == 200, "the server goes on after refusing a request"
