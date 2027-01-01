"""``serve`` with an embedding, a reranking and a chat server behind it, all three over real HTTP.

The model servers are one scripted server (no model runs). Each of them fails in turn, and the
tests read what a caller sees, what the log keeps and what ``/metrics`` counts.
"""

import json
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

import httpx
import pytest

from rag_system.embeddings import HashingEmbedder
from tests.served_process import environment_without_rag_settings, serving

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"
DIMENSIONS = 64
RERANK_DEPTH = 8
QUESTION = "How long does a worker lease last?"
INTERNAL_DETAIL = "gpu-node-7 is out of memory"

type Service = Literal["embeddings", "rerank", "chat"]
type Failure = Literal["down", "error", "unusable"]

PATHS: dict[str, Service] = {
    "/embeddings/v1/embeddings": "embeddings",
    "/rerank/v1/rerank": "rerank",
    "/chat/v1/chat/completions": "chat",
}
SERVICES: tuple[Service, ...] = ("embeddings", "rerank", "chat")
API_KEYS: dict[Service, str] = {service: f"key-for-{service}" for service in SERVICES}


class ModelServers(ThreadingHTTPServer):
    """Answers as the three model servers; ``fail`` makes one of them fail."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.calls: list[tuple[Service, dict[str, Any]]] = []
        self.authorization: dict[Service, set[str | None]] = {name: set() for name in SERVICES}
        self._failing: tuple[Service, Failure] | None = None
        self._failures_left: int | None = None

    def reset(self) -> None:
        self.calls.clear()
        self._failing = self._failures_left = None

    def fail(self, service: Service, failure: Failure, *, times: int | None = None) -> None:
        """Fail the next ``times`` requests to ``service``, or all of them."""
        self._failing, self._failures_left = (service, failure), times

    def next_failure(self, service: Service) -> Failure | None:
        if self._failing is None or self._failing[0] != service or self._failures_left == 0:
            return None
        if self._failures_left is not None:
            self._failures_left -= 1
        return self._failing[1]

    def called(self) -> list[Service]:
        return [service for service, _ in self.calls]


class _Handler(BaseHTTPRequestHandler):
    server: ModelServers

    def do_POST(self) -> None:
        service = PATHS[self.path]
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((service, request))
        self.server.authorization[service].add(self.headers["Authorization"])
        failure = self.server.next_failure(service)
        if failure == "down":
            return  # The connection closes without a response.
        if failure == "error":
            self._send(500, {"error": {"message": INTERNAL_DETAIL}})
        elif failure == "unusable":
            self._send(200, {"unexpected": INTERNAL_DETAIL})
        else:
            self._send(200, _reply(service, request))

    def _send(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the requests out of the test output."""


def _reply(service: Service, request: dict[str, Any]) -> dict[str, Any]:
    if service == "embeddings":
        vectors = HashingEmbedder(dimensions=DIMENSIONS).embed_documents(request["input"])
        return {"data": [{"index": i, "embedding": list(v)} for i, v in enumerate(vectors)]}
    if service == "rerank":
        # The later a candidate was sent, the better: the opposite of the first-stage order.
        count = len(request["documents"])
        return {"results": [{"index": i, "relevance_score": float(i)} for i in range(count)]}
    return {"choices": [{"message": {"content": "Ten minutes [1]."}, "finish_reason": "stop"}]}


@dataclass(frozen=True)
class ServedApp:
    """A running ``serve`` process and the model servers it uses."""

    client: httpx.Client
    models: ModelServers
    log_path: Path

    def ask(self, request_id: str = "ask") -> httpx.Response:
        return self.client.post(
            "/ask", json={"question": QUESTION, "top_k": 3}, headers={"X-Request-ID": request_id}
        )

    def stage_counts(self) -> dict[tuple[str, str], int]:
        """Calls by stage and outcome, from ``/metrics``."""
        series = re.findall(
            r'^rag_stage_duration_seconds_count\{stage="(\w+)",outcome="(\w+)"\} (\d+)$',
            self.client.get("/metrics").text,
            re.MULTILINE,
        )
        return {(stage, outcome): int(count) for stage, outcome, count in series}

    def log_entries(self, request_id: str) -> list[dict[str, Any]]:
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        entries = [json.loads(line) for line in lines if line.startswith("{")]
        return [entry for entry in entries if entry.get("request_id") == request_id]


@pytest.fixture(scope="module")
def running(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ServedApp]:
    folder = tmp_path_factory.mktemp("serve")
    with ModelServers() as models:
        threading.Thread(target=models.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{models.server_address[1]}"
        env = environment_without_rag_settings(
            RAG_EMBEDDINGS__PROVIDER="openai_compatible",
            RAG_EMBEDDINGS__MODEL="scripted-embedder",
            RAG_EMBEDDINGS__DIMENSIONS=str(DIMENSIONS),
            RAG_EMBEDDINGS__BASE_URL=f"{base}/embeddings/v1",
            RAG_EMBEDDINGS__API_KEY=API_KEYS["embeddings"],
            RAG_EMBEDDINGS__MAX_RETRIES="1",
            RAG_RERANKING__HTTP__MODEL="scripted-reranker",
            RAG_RERANKING__HTTP__BASE_URL=f"{base}/rerank/v1",
            RAG_RERANKING__HTTP__API_KEY=API_KEYS["rerank"],
            RAG_RERANKING__HTTP__MAX_RETRIES="1",
            RAG_GENERATION__MODEL="scripted-chat",
            RAG_GENERATION__BASE_URL=f"{base}/chat/v1",
            RAG_GENERATION__API_KEY=API_KEYS["chat"],
            RAG_GENERATION__MAX_RETRIES="1",
            NO_PROXY="127.0.0.1",
        )
        options = ("--retriever", "hybrid", "--reranker", "http")
        depth = ("--rerank-depth", str(RERANK_DEPTH))
        log_path = folder / "stderr.log"
        try:
            with serving(
                str(CORPUS), *options, *depth, cwd=folder, log_path=log_path, env=env
            ) as client:
                yield ServedApp(client, models, log_path)
        finally:
            models.shutdown()


@pytest.fixture
def service(running: ServedApp) -> ServedApp:
    running.models.reset()
    return running


def test_an_answer_passes_through_all_three_servers(service: ServedApp) -> None:
    response = service.ask()

    assert response.status_code == 200
    assert service.models.called() == ["embeddings", "rerank", "chat"]
    (_, embedded), (_, reranked), (_, asked) = service.models.calls
    assert embedded["input"] == [QUESTION]
    assert (reranked["query"], len(reranked["documents"])) == (QUESTION, RERANK_DEPTH)

    body = response.json()
    texts = [passage["text"] for passage in body["passages"]]
    assert texts == reranked["documents"][::-1][:3], "the reranker's order reaches the answer"
    prompt = asked["messages"][-1]["content"]
    assert all(text in prompt for text in texts)
    assert (body["answer"], body["model"]) == ("Ten minutes [1].", "scripted-chat")
    assert [citation["chunk_id"] for citation in body["citations"]] == [
        body["passages"][0]["chunk_id"]
    ]


@pytest.mark.parametrize("failing", SERVICES)
@pytest.mark.parametrize(
    ("failure", "status", "suffix", "attempts"),
    [("down", 503, "unavailable", 2), ("error", 502, "error", 2), ("unusable", 502, "error", 1)],
)
def test_one_failing_server_fails_only_what_needs_it(
    service: ServedApp,
    failing: Service,
    failure: Failure,
    status: int,
    suffix: str,
    attempts: int,
) -> None:
    request_id = f"{failing}-{failure}"
    before = service.stage_counts()
    service.models.fail(failing, failure)

    response = service.ask(request_id)

    assert response.status_code == status
    error = response.json()["error"]
    name = {"embeddings": "embedding", "rerank": "reranker", "chat": "chat_model"}[failing]
    assert (error["type"], error["request_id"]) == (f"{name}_{suffix}", request_id)
    reached = SERVICES[: SERVICES.index(failing)]
    assert service.models.called() == [*reached, *[failing] * attempts], "nothing runs after it"

    after = service.stage_counts()
    changed = {key: n - before.get(key, 0) for key, n in after.items() if n != before.get(key, 0)}
    if failing == "chat":
        assert changed == {("retrieval", "ok"): 1, ("generation", "error"): 1}
    else:
        assert changed == {("retrieval", "error"): 1}

    # The cause is in the log under the same request id, and only there.
    (logged,) = [e for e in service.log_entries(request_id) if e["level"] == "error"]
    assert "failed: " in logged["message"]
    if failure == "error":
        assert INTERNAL_DETAIL in logged["message"]
    assert INTERNAL_DETAIL not in response.text
    assert "127.0.0.1" not in response.text

    search = service.client.post("/search", json={"query": QUESTION})
    assert search.status_code == (200 if failing == "chat" else status)
    assert service.client.get("/health").status_code == 200

    service.models.reset()
    assert service.ask().status_code == 200, "the process answers again once the server does"


@pytest.mark.parametrize("failing", SERVICES)
def test_one_failed_request_is_retried_and_the_caller_sees_nothing(
    service: ServedApp, failing: Service
) -> None:
    service.models.fail(failing, "error", times=1)

    assert service.ask().status_code == 200
    assert service.models.called().count(failing) == 2


def test_each_server_gets_its_own_key_and_no_key_is_logged(service: ServedApp) -> None:
    service.models.fail("chat", "error")
    service.ask()

    assert service.models.authorization == {
        name: {f"Bearer {key}"} for name, key in API_KEYS.items()
    }
    log = service.log_path.read_text(encoding="utf-8")
    assert log
    assert not [key for key in API_KEYS.values() if key in log]
