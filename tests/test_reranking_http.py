"""The HTTP reranker: the client over httpx.MockTransport, the commands over a localhost server.

Neither is a reranking model. The localhost server scores a document by the query words it
contains, so a test can tell whether the returned scores decide the order.
"""

import io
import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from rag_system.cli import EXIT_FAILURES, EXIT_OK, EXIT_USAGE, main
from rag_system.config import RerankerProvider, RerankingSettings, RerankServerSettings
from rag_system.evaluation import load_records
from rag_system.reranking import (
    HttpReranker,
    RerankingRetriever,
    RerankProviderError,
    RerankResponseError,
    build_reranker,
)
from tests.test_reranking import RecordingRetriever, candidates, ranked

API_KEY = "sk-test-secret-value"
BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood"


def scored(*scores: float, first_index: int = 0) -> httpx.Response:
    results = [
        {"index": index, "relevance_score": score}
        for index, score in enumerate(scores, start=first_index)
    ]
    return httpx.Response(200, json={"results": results})


class Recorder:
    """Returns the given responses in order and keeps the requests."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.requests: list[httpx.Request] = []
        self._responses = list(responses)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def make_reranker(
    handler: Recorder, *, api_key: str | None = None, sleeps: list[float] | None = None
) -> HttpReranker:
    return HttpReranker(
        model="rerank-model",
        base_url="http://rerank.test/v1/",
        api_key=SecretStr(api_key) if api_key else None,
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep=(sleeps if sleeps is not None else []).append,
    )


class TestHttpReranker:
    hits = candidates("alpha", "beta", "gamma")

    def test_sends_every_candidate_and_orders_by_the_returned_scores(self) -> None:
        recorder = Recorder(scored(-1.5, 0.2, 7))
        with make_reranker(recorder, api_key=API_KEY) as reranker:
            reranked = reranker.rerank("which letter?", self.hits, 2)

        assert ranked(reranked) == [("gamma", 7.0), ("beta", 0.2)]
        assert [(hit.retrieval_rank, hit.retrieval_score) for hit in reranked] == [
            (3, 8.0),
            (2, 9.0),
        ]
        (request,) = recorder.requests
        assert str(request.url) == "http://rerank.test/v1/rerank"
        assert request.headers["Authorization"] == f"Bearer {API_KEY}"
        assert json.loads(request.content) == {
            "model": "rerank-model",
            "query": "which letter?",
            "documents": ["alpha", "beta", "gamma"],
            "top_n": 3,
        }

    def test_results_are_matched_by_index_not_by_position(self) -> None:
        body = {
            "results": [
                {"index": 2, "relevance_score": 0.9, "document": {"text": "ignored"}},
                {"index": 0, "relevance_score": 0.5},
                {"index": 1, "relevance_score": 0.1},
            ]
        }
        reranker = make_reranker(Recorder(httpx.Response(200, json=body)))
        assert ranked(reranker.rerank("q", self.hits, 3)) == [
            ("gamma", 0.9),
            ("alpha", 0.5),
            ("beta", 0.1),
        ]

    def test_equal_scores_keep_the_first_stage_order(self) -> None:
        reranker = make_reranker(Recorder(scored(0.5, 0.5, 0.5)))
        assert [hit.retrieval_rank for hit in reranker.rerank("q", self.hits, 3)] == [1, 2, 3]

    def test_no_request_without_candidates_or_with_invalid_arguments(self) -> None:
        recorder = Recorder()
        reranker = make_reranker(recorder)
        assert reranker.rerank("q", [], 3) == []
        with pytest.raises(ValueError, match="query must not be empty"):
            reranker.rerank(" ", self.hits, 3)
        with pytest.raises(ValueError, match="top_k must be positive"):
            reranker.rerank("q", self.hits, 0)
        assert recorder.requests == []

    @pytest.mark.parametrize(
        "response",
        [
            scored(0.1, 0.2),
            scored(0.1, 0.2, 0.3, 0.4),
            scored(0.1, 0.2, 0.3, first_index=1),
            httpx.Response(
                200, json={"results": [{"index": 0, "relevance_score": s} for s in (1, 2, 3)]}
            ),
            httpx.Response(200, json=[{"index": 0, "score": 0.5}]),
            httpx.Response(200, json={"results": [{"index": 0, "relevance_score": "high"}]}),
            httpx.Response(200, text='{"results": [{"index": 0, "relevance_score": NaN}]}'),
            httpx.Response(200, text="<html>not json</html>"),
        ],
    )
    def test_a_response_that_does_not_score_each_candidate_once_is_an_error(
        self, response: httpx.Response
    ) -> None:
        with pytest.raises(RerankResponseError):
            make_reranker(Recorder(response)).rerank("q", self.hits, 3)

    def test_rate_limits_and_transport_errors_are_retried(self) -> None:
        sleeps: list[float] = []
        recorder = Recorder(
            httpx.Response(429, headers={"Retry-After": "3"}),
            httpx.ConnectError("refused"),
            scored(1, 2, 3),
        )
        reranker = make_reranker(recorder, sleeps=sleeps)
        assert len(reranker.rerank("q", self.hits, 3)) == 3
        assert sleeps == [3.0, 1.0]

    def test_an_unreachable_server_has_no_status_code(self) -> None:
        recorder = Recorder(*[httpx.ConnectError("refused")] * 3)
        with pytest.raises(RerankProviderError, match=r"failed after 3 attempt\(s\)") as caught:
            make_reranker(recorder).rerank("q", self.hits, 3)
        assert caught.value.status_code is None

    def test_the_api_key_never_appears_in_errors_logs_or_repr(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        echo = f"bad key {API_KEY}"
        recorder = Recorder(httpx.Response(503, text=echo), httpx.Response(401, text=echo))
        reranker = make_reranker(recorder, api_key=API_KEY)
        with caplog.at_level(logging.DEBUG), pytest.raises(RerankProviderError) as caught:
            reranker.rerank("q", self.hits, 3)
        assert caught.value.status_code == 401
        assert len(recorder.requests) == 2  # 503 is retried, 401 is not
        assert "rerank request to model rerank-model failed (HTTP 503); retry 1/2" in caplog.text
        for text in (str(caught.value), caplog.text, repr(reranker)):
            assert API_KEY not in text

    def test_the_retriever_closes_the_client(self) -> None:
        reranker = make_reranker(Recorder())
        RerankingRetriever(RecordingRetriever(self.hits), reranker).close()
        with pytest.raises(RuntimeError, match="closed"):
            reranker.rerank("q", self.hits, 1)


class TestBuildReranker:
    def test_builds_the_http_reranker(self) -> None:
        server = RerankServerSettings(model="m", base_url="http://rerank.test/v1")
        reranker = build_reranker(RerankingSettings(provider=RerankerProvider.HTTP, http=server))
        assert isinstance(reranker, HttpReranker)
        assert reranker.name == "http:m"
        assert "http://rerank.test/v1/rerank" in repr(reranker)
        reranker.close()

    def test_a_model_name_is_required(self) -> None:
        with pytest.raises(ValueError, match="RAG_RERANKING__HTTP__MODEL"):
            build_reranker(RerankingSettings(provider=RerankerProvider.HTTP))


class RerankServer:
    def __init__(self) -> None:
        self.status = 200
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                words = set(body["query"].lower().split())
                results = [
                    {"index": i, "relevance_score": len(words & set(text.lower().split()))}
                    for i, text in enumerate(body["documents"])
                ]
                data = json.dumps({"results": results}).encode()
                self.send_response(outer.status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)


@pytest.fixture
def rerank_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[RerankServer]:
    server = RerankServer()
    thread = threading.Thread(target=server.http.serve_forever, daemon=True)
    thread.start()
    port = server.http.server_address[1]
    monkeypatch.setenv("RAG_RERANKING__HTTP__MODEL", "word-count")
    monkeypatch.setenv("RAG_RERANKING__HTTP__BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("RAG_RERANKING__HTTP__MAX_RETRIES", "0")
    yield server
    server.http.shutdown()
    server.http.server_close()
    thread.join()


class TestEvaluateCommand:
    def run(self, *options: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        argv = [
            "evaluate", str(BENCHMARK / "corpus"), str(BENCHMARK / "queries.jsonl"),
            "--retriever", "bm25", "--reranker", "http", *options,
        ]  # fmt: skip
        return main(argv, out=out, err=err), out.getvalue(), err.getvalue()

    def test_a_record_names_the_model_but_not_the_server(
        self, rerank_server: RerankServer, tmp_path: Path
    ) -> None:
        output = tmp_path / "results.jsonl"
        code, out, err = self.run("--rerank-depth", "12", "--output", str(output))

        assert code == EXIT_OK, err
        assert out.startswith("rerank:http:word-count,depth=12[bm25:k1=1.2,b=0.75]")
        assert len(rerank_server.requests) == 31
        assert max(len(request["documents"]) for request in rerank_server.requests) == 12
        assert "127.0.0.1" not in output.read_text(encoding="utf-8")
        (record,) = load_records(output)
        assert record.reranking is not None
        assert record.reranking.provider is RerankerProvider.HTTP
        assert record.reranking.candidate_depth == 12

    def test_a_failing_server_records_nothing(
        self, rerank_server: RerankServer, tmp_path: Path
    ) -> None:
        rerank_server.status = 500
        output = tmp_path / "results.jsonl"
        code, out, err = self.run("--output", str(output))
        assert (code, out) == (EXIT_FAILURES, "")
        assert "error: reranking failed:" in err
        assert "HTTP 500" in err
        assert not output.exists()

    def test_a_missing_model_name_is_a_usage_error(self) -> None:
        code, _, err = self.run()
        assert code == EXIT_USAGE
        assert "--reranker http needs RAG_RERANKING__HTTP__MODEL" in err


def test_ask_reports_a_reranking_failure(
    rerank_server: RerankServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    rerank_server.status = 404
    monkeypatch.setenv("RAG_GENERATION__MODEL", "never-called")
    out, err = io.StringIO(), io.StringIO()
    argv = ["ask", str(BENCHMARK / "corpus"), "What is a lease?", "--reranker", "http"]
    assert main(argv, out=out, err=err) == EXIT_FAILURES
    assert "error: reranking failed:" in err.getvalue()
    assert out.getvalue() == ""
