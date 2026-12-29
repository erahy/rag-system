"""The ``serve`` command: usage errors, and one real server process driven over HTTP."""

import io
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from rag_system.cli import EXIT_FAILURES, EXIT_USAGE, main

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["serve", *argv], out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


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


def environment_without_rag_settings(**settings: str) -> dict[str, str]:
    """The current environment without RAG_* variables, plus ``settings``."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("RAG_")}
    env.update(settings)
    return env


@contextmanager
def serving(
    *args: str, cwd: Path, log_path: Path, env: Mapping[str, str] | None = None
) -> Iterator[httpx.Client]:
    """Run ``python -m rag_system serve ARGS`` on a free port until the block ends.

    Yields a client once ``/health`` answers; stderr goes to ``log_path``. The process is
    terminated on exit.
    """
    port = free_port()
    argv = [sys.executable, "-m", "rag_system", "serve", *args, "--port", str(port)]
    process_env = dict(env) if env is not None else environment_without_rag_settings()
    with (
        log_path.open("w", encoding="utf-8") as log,
        subprocess.Popen(
            argv, stdout=subprocess.DEVNULL, stderr=log, cwd=cwd, env=process_env
        ) as app,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client,
    ):
        try:
            deadline = time.monotonic() + 30
            while True:
                try:
                    client.get("/health")
                    break
                except httpx.ConnectError:
                    assert app.poll() is None, log_path.read_text(encoding="utf-8")
                    assert time.monotonic() < deadline, "server did not start within 30 s"
                    time.sleep(0.1)
            yield client
        finally:
            app.terminate()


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
