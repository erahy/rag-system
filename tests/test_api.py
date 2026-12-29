"""The HTTP API over the Driftwood corpus. Answers come from a scripted, non-LLM model."""

import asyncio
import json
import logging
import re
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.types import Message, Receive, Scope, Send

from rag_system.api import create_app
from rag_system.api.metrics import ServiceMetrics
from rag_system.api.middleware import BodyLimitMiddleware
from rag_system.config import (
    ApiSettings,
    ChunkingSettings,
    ChunkingStrategy,
    GenerationSettings,
    RetrievalMethod,
    RetrievalSettings,
)
from rag_system.corpus_index import CorpusIndex, build_corpus_index
from rag_system.embeddings.errors import (
    EmbeddingError,
    EmbeddingProviderError,
    EmbeddingResponseError,
)
from rag_system.generation import (
    INSUFFICIENT_CONTEXT_ANSWER,
    ChatMessage,
    ChatModel,
    OpenAICompatibleChatModel,
    ScriptedChatModel,
)
from rag_system.observability import request_id_var
from rag_system.reranking import RerankingError, RerankProviderError, RerankResponseError
from rag_system.storage.base import MetadataFilter, SearchHit, StorageUnavailableError
from tests.pdf_builder import build_text_pdf

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"
QUESTION = "What happens to a job when its worker process dies mid-task?"
REQUEST_LOGGER = "rag_system.api.requests"


@pytest.fixture(scope="module")
def index() -> CorpusIndex:
    return build_corpus_index(
        CORPUS,
        chunking=ChunkingSettings(
            strategy=ChunkingStrategy.MARKDOWN, chunk_size=300, chunk_overlap=50
        ),
        retrieval=RetrievalSettings(method=RetrievalMethod.BM25),
    )


@pytest.fixture
def client(index: CorpusIndex) -> Iterator[TestClient]:
    with TestClient(create_app(index)) as test_client:
        yield test_client


def ask_client(
    index: CorpusIndex, model: ChatModel, generation: GenerationSettings | None = None
) -> TestClient:
    return TestClient(create_app(index, chat_model=model, generation=generation))


def http_model(handler: httpx.MockTransport) -> OpenAICompatibleChatModel:
    return OpenAICompatibleChatModel(
        model="m",
        base_url="http://internal-llm.test/v1",
        api_key=SecretStr("test-key"),
        max_retries=0,
        transport=handler,
    )


def request_fields(caplog: pytest.LogCaptureFixture) -> dict[str, object]:
    (record,) = [r for r in caplog.records if r.name == REQUEST_LOGGER and r.msg == "request"]
    fields: dict[str, object] = record.__dict__["fields"]
    return fields


def test_health_describes_the_index(client: TestClient, index: CorpusIndex) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "documents": 7,
        "chunks": index.chunk_count,
        "skipped_files": 0,
        "retriever": "bm25:k1=1.2,b=0.75",
        "chat_model": None,
    }


def test_search_returns_ranked_spans_of_the_documents(
    client: TestClient, index: CorpusIndex
) -> None:
    response = client.post("/search", json={"query": QUESTION, "top_k": 3})
    assert response.status_code == 200
    hits = response.json()["hits"]
    expected = index.retriever.retrieve(QUESTION, 3)
    assert [hit["chunk_id"] for hit in hits] == [hit.chunk.id for hit in expected]
    assert [hit["rank"] for hit in hits] == [1, 2, 3]
    for hit in hits:
        text = index.documents[hit["document_id"]].text
        assert text[hit["start"] : hit["end"]] == hit["text"]
        assert (CORPUS / hit["source"]).is_file()


def test_responses_do_not_reveal_the_corpus_location(index: CorpusIndex) -> None:
    client = ask_client(index, ScriptedChatModel(["Ready again [1]."]))
    for path, body in (("/search", {"query": QUESTION}), ("/ask", {"question": QUESTION})):
        response = client.post(path, json=body)
        assert response.status_code == 200
        assert CORPUS.as_posix() not in response.text


def test_search_filters_by_document_and_metadata(client: TestClient) -> None:
    everything = client.post("/search", json={"query": QUESTION, "top_k": 50}).json()["hits"]
    last = everything[-1]

    by_document = client.post(
        "/search",
        json={"query": QUESTION, "top_k": 50, "filters": {"document_id": last["document_id"]}},
    ).json()["hits"]
    assert by_document
    assert {hit["document_id"] for hit in by_document} == {last["document_id"]}

    headed = next(hit for hit in everything if "heading_path" in hit["metadata"])
    heading = headed["metadata"]["heading_path"]
    by_heading = client.post(
        "/search", json={"query": QUESTION, "top_k": 50, "filters": {"heading_path": heading}}
    ).json()["hits"]
    assert by_heading
    assert {hit["metadata"]["heading_path"] for hit in by_heading} == {heading}


@pytest.mark.parametrize(
    ("filters", "sources"),
    [
        ({"source": "overview.md"}, {"overview.md"}),
        ({"media_type": "text/html"}, {"operations.html"}),
        ({"media_type": "text/markdown", "source": "operations.html"}, set()),
        ({"source": "no-such-file.md"}, set()),
    ],
)
def test_search_filters_by_document_fields(
    client: TestClient, filters: dict[str, str], sources: set[str]
) -> None:
    response = client.post("/search", json={"query": QUESTION, "top_k": 50, "filters": filters})
    assert response.status_code == 200
    assert {hit["source"] for hit in response.json()["hits"]} == sources


def test_a_title_in_a_response_works_as_a_filter(client: TestClient) -> None:
    everything = client.post("/search", json={"query": QUESTION, "top_k": 50}).json()["hits"]
    assert {hit["title"] is None for hit in everything} == {True, False}
    for title in {hit["title"] for hit in everything}:
        hits = client.post(
            "/search", json={"query": QUESTION, "top_k": 50, "filters": {"title": title}}
        ).json()["hits"]
        assert [hit["chunk_id"] for hit in hits] == [
            hit["chunk_id"] for hit in everything if hit["title"] == title
        ]


def test_search_without_matches_is_an_empty_list(client: TestClient) -> None:
    response = client.post("/search", json={"query": "zzzzqqqq"})
    assert response.status_code == 200
    assert response.json()["hits"] == []


@pytest.mark.parametrize(
    ("path", "body", "field"),
    [
        ("/search", {}, "query"),
        ("/search", {"query": "   "}, "query"),
        ("/search", {"query": "x" * 2001}, "query"),
        ("/search", {"query": "x", "top_k": 0}, "top_k"),
        ("/search", {"query": "x", "top_k": 51}, "top_k"),
        ("/search", {"query": "x", "topk": 3}, "topk"),
        ("/search", {"query": "x", "filters": {"a": [1]}}, "filters.a"),
        ("/ask", {"question": ""}, "question"),
        ("/ask", {"question": "x", "top_k": 0}, "top_k"),
    ],
)
def test_invalid_bodies_name_the_field(
    client: TestClient, path: str, body: dict[str, object], field: str
) -> None:
    response = client.post(path, json=body)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["type"] == "invalid_request"
    assert any(name.startswith(field) for name in error["fields"])
    assert field in error["message"]


def test_malformed_json_is_an_invalid_request(client: TestClient) -> None:
    response = client.post(
        "/search", content=b"{not json", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request"


def padded_search(size: int) -> bytes:
    """A valid /search body of exactly ``size`` bytes (JSON allows trailing spaces)."""
    return json.dumps({"query": "worker lease"}).encode().ljust(size)


def in_chunks(body: bytes, sent: list[int]) -> Iterator[bytes]:
    for start in range(0, len(body), 500):
        sent.append(start)
        yield body[start : start + 500]


@pytest.mark.parametrize("chunked", [False, True])
def test_a_body_at_the_limit_is_accepted_and_one_byte_more_is_413(
    index: CorpusIndex, chunked: bool, caplog: pytest.LogCaptureFixture
) -> None:
    client = TestClient(create_app(index, api=ApiSettings(max_body_bytes=2048)))

    def post(size: int) -> httpx.Response:
        body = padded_search(size)
        headers = {"Content-Type": "application/json", "X-Request-ID": f"size-{size}"}
        content = in_chunks(body, []) if chunked else body
        response: httpx.Response = client.post("/search", content=content, headers=headers)
        return response

    accepted = post(2048)
    assert accepted.status_code == 200
    assert accepted.json()["hits"]

    caplog.set_level(logging.INFO)
    refused = post(2049)
    assert refused.status_code == 413
    assert refused.json()["error"] == {
        "type": "request_too_large",
        "message": "The request body is larger than 2048 bytes.",
        "request_id": "size-2049",
        "fields": [],
    }
    assert refused.headers["Connection"] == "close"
    assert request_fields(caplog)["status"] == 413


def run_body_limit(
    messages: list[Message], headers: list[tuple[bytes, bytes]]
) -> tuple[list[Message], list[Message], int]:
    """Drive the middleware alone: what the app received, what was sent, messages left unread."""
    received: list[Message] = []
    sent: list[Message] = []
    left = list(messages)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        received.extend([await receive() for _ in messages])

    async def receive() -> Message:
        return left.pop(0)

    async def send(message: Message) -> None:
        sent.append(message)

    scope: Scope = {"type": "http", "headers": headers}
    asyncio.run(BodyLimitMiddleware(app, max_bytes=10)(scope, receive, send))
    return received, sent, len(left)


def body_part(body: bytes, *, more: bool) -> Message:
    return {"type": "http.request", "body": body, "more_body": more}


def test_a_declared_length_over_the_limit_is_refused_without_reading() -> None:
    received, sent, unread = run_body_limit(
        [body_part(b"x" * 11, more=False)], [(b"content-length", b"11")]
    )
    assert (received, sent[0]["status"], unread) == ([], 413, 1)


def test_a_growing_body_is_refused_as_soon_as_it_passes_the_limit() -> None:
    parts = [body_part(b"x" * 6, more=True) for _ in range(5)]
    received, sent, unread = run_body_limit(parts, [])
    assert (received, sent[0]["status"], unread) == ([], 413, 3)


def test_accepted_messages_and_a_disconnect_reach_the_app_unchanged() -> None:
    whole = [body_part(b"abc", more=True), body_part(b"def", more=False)]
    after = [*whole, {"type": "http.disconnect"}]
    assert run_body_limit(after, []) == (after, [], 0)

    cut_off = [body_part(b"abc", more=True), {"type": "http.disconnect"}]
    assert run_body_limit(cut_off, []) == (cut_off, [], 0)


def test_unknown_path_and_wrong_method_use_the_error_envelope(client: TestClient) -> None:
    missing = client.get("/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["type"] == "http_error"
    wrong_method = client.get("/search")
    assert wrong_method.status_code == 405
    assert wrong_method.headers["Allow"] == "POST"


def test_ask_returns_the_answer_with_resolved_citations(index: CorpusIndex) -> None:
    model = ScriptedChatModel(["The job becomes ready again [3]. See [9]."])
    response = ask_client(index, model).post("/ask", json={"question": QUESTION, "top_k": 4})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The job becomes ready again [3]. See [9]."
    assert body["model"] == "scripted-test-double"
    assert (body["declined"], body["uncited"], body["invalid_markers"]) == (False, False, [9])
    assert [passage["rank"] for passage in body["passages"]] == [1, 2, 3, 4]
    (citation,) = body["citations"]
    cited = body["passages"][2]
    assert citation == {
        "number": 3,
        **{
            key: cited[key]
            for key in ("chunk_id", "document_id", "source", "start", "end", "pages")
        },
    }


def test_ask_uses_configured_top_k_and_context_budget(index: CorpusIndex) -> None:
    settings = GenerationSettings(top_k=3, context_char_budget=400)
    model = ScriptedChatModel(["Ready again [1]."])
    body = ask_client(index, model, settings).post("/ask", json={"question": QUESTION}).json()
    assert len(body["passages"]) + body["dropped_passages"] == 3
    assert body["dropped_passages"] > 0


def test_ask_applies_filters_before_generation(index: CorpusIndex) -> None:
    model = ScriptedChatModel(["unused"])
    response = ask_client(index, model).post(
        "/ask", json={"question": QUESTION, "filters": {"document_id": "no-such-document"}}
    )
    body = response.json()
    assert (body["model_called"], body["declined"]) == (False, True)
    assert body["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert model.calls == []


def test_ask_filters_by_source(index: CorpusIndex) -> None:
    body = (
        ask_client(index, ScriptedChatModel(["Ready again [1]."]))
        .post("/ask", json={"question": QUESTION, "filters": {"source": "overview.md"}})
        .json()
    )
    assert {passage["source"] for passage in body["passages"]} == {"overview.md"}


def test_ask_without_a_chat_model_is_503(client: TestClient) -> None:
    response = client.post("/ask", json={"question": QUESTION})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "chat_model_not_configured"


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


@pytest.mark.parametrize(
    ("transport", "status", "error_type"),
    [
        (httpx.MockTransport(_refuse), 503, "chat_model_unavailable"),
        (
            httpx.MockTransport(lambda _: httpx.Response(401, json={"error": "upstream detail"})),
            502,
            "chat_model_error",
        ),
        (
            httpx.MockTransport(lambda _: httpx.Response(200, json={"upstream": "detail"})),
            502,
            "chat_model_error",
        ),
    ],
)
def test_chat_model_failures_are_logged_but_not_exposed(
    index: CorpusIndex,
    caplog: pytest.LogCaptureFixture,
    transport: httpx.MockTransport,
    status: int,
    error_type: str,
) -> None:
    with http_model(transport) as model:
        response = ask_client(index, model).post("/ask", json={"question": QUESTION})
    assert response.status_code == status
    assert response.json()["error"]["type"] == error_type
    assert "internal-llm" not in response.text
    assert "upstream" not in response.text
    assert "answer generation failed" in caplog.text


class _FailingRetriever:
    name = "failing"

    def __init__(self, error: Exception) -> None:
        self._error = error

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        raise self._error


@pytest.mark.parametrize(
    ("error", "status", "error_type"),
    [
        (EmbeddingProviderError("http://secret-host refused"), 503, "embedding_unavailable"),
        (EmbeddingProviderError("secret-host 500", status_code=500), 502, "embedding_error"),
        (EmbeddingResponseError("secret-host"), 502, "embedding_error"),
    ],
)
def test_query_embedding_failures(
    index: CorpusIndex, error: EmbeddingError, status: int, error_type: str
) -> None:
    broken = replace(index, retriever=_FailingRetriever(error))
    response = TestClient(create_app(broken)).post("/search", json={"query": "x"})
    assert response.status_code == status
    assert response.json()["error"]["type"] == error_type
    assert "secret-host" not in response.text


@pytest.mark.parametrize(
    ("error", "status", "error_type"),
    [
        (RerankProviderError("http://secret-host refused"), 503, "reranker_unavailable"),
        (RerankProviderError("secret-host 401", status_code=401), 502, "reranker_error"),
        (RerankResponseError("secret-host"), 502, "reranker_error"),
    ],
)
def test_reranking_failures(
    index: CorpusIndex, error: RerankingError, status: int, error_type: str
) -> None:
    broken = replace(index, retriever=_FailingRetriever(error))
    response = TestClient(create_app(broken)).post("/search", json={"query": "x"})
    assert response.status_code == status
    assert response.json()["error"]["type"] == error_type
    assert "secret-host" not in response.text


def test_unreachable_vector_store_is_503_without_details(index: CorpusIndex) -> None:
    error = StorageUnavailableError("connection to secret-host:5442 lost")
    broken = replace(index, retriever=_FailingRetriever(error))
    response = TestClient(create_app(broken)).post("/search", json={"query": "x"})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "vector_store_unavailable"
    assert "secret-host" not in response.text


def test_unexpected_errors_are_a_generic_500_with_the_request_id(
    index: CorpusIndex, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    broken = replace(index, retriever=_FailingRetriever(RuntimeError("secret detail")))
    response = TestClient(create_app(broken)).post(
        "/search", json={"query": "x"}, headers={"X-Request-ID": "req-7"}
    )
    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "req-7"
    assert response.json()["error"] == {
        "type": "internal_error",
        "message": "Unexpected server error.",
        "request_id": "req-7",
        "fields": [],
    }
    assert "RuntimeError: secret detail" in caplog.text
    assert request_fields(caplog)["status"] == 500


def test_request_log_line_has_counts_but_not_the_question(
    index: CorpusIndex, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    model = ScriptedChatModel(["Ready again [1] [8]."])
    ask_client(index, model).post("/ask?token=abc", json={"question": QUESTION, "top_k": 2})

    fields = request_fields(caplog)
    duration = fields.pop("duration_ms")
    assert isinstance(duration, float)
    assert duration >= 0
    assert fields == {
        "method": "POST",
        "path": "/ask",
        "status": 200,
        "top_k": 2,
        "model": "scripted-test-double",
        "passages": 2,
        "dropped_passages": 0,
        "citations": 1,
        "invalid_markers": 1,
        "declined": False,
        "uncited": False,
    }
    assert QUESTION not in json.dumps(fields)


@pytest.mark.parametrize("given", ["bad id", "x" * 65, "a\tb", ""])
def test_unusable_request_ids_are_replaced(client: TestClient, given: str) -> None:
    response = client.get("/health", headers={"X-Request-ID": given})
    assert response.headers["X-Request-ID"] != given
    assert len(response.headers["X-Request-ID"]) == 32


def test_request_id_reaches_code_running_in_worker_threads(index: CorpusIndex) -> None:
    seen: list[str | None] = []

    class RecordingModel:
        model_name = "recording"

        def complete(self, messages: Sequence[ChatMessage]) -> str:
            seen.append(request_id_var.get())
            return "Ready again [1]."

    client = ask_client(index, RecordingModel())
    for request_id in ("first", "second"):
        client.post("/ask", json={"question": QUESTION}, headers={"X-Request-ID": request_id})
    assert seen == ["first", "second"]
    assert request_id_var.get() is None


def test_openapi_documents_the_error_body(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    for status in ("413", "422", "502", "503"):
        schema = paths["/ask"]["post"]["responses"][status]["content"]["application/json"]["schema"]
        assert schema == {"$ref": "#/components/schemas/ErrorResponse"}


def test_pdf_pages_are_in_search_hits_and_citations(tmp_path: Path) -> None:
    (tmp_path / "manual.pdf").write_bytes(
        build_text_pdf(["Installation needs Python.", "Workers poll the queue every second."])
    )
    (tmp_path / "notes.txt").write_text("Unrelated notes about colours.", encoding="utf-8")
    pdf_index = build_corpus_index(
        tmp_path,
        chunking=ChunkingSettings(chunk_size=40, chunk_overlap=0),
        retrieval=RetrievalSettings(method=RetrievalMethod.BM25),
    )
    model = ScriptedChatModel(["Every second [1]."])
    with TestClient(create_app(pdf_index, chat_model=model)) as test_client:
        paged = test_client.post("/search", json={"query": "workers poll"}).json()
        plain = test_client.post("/search", json={"query": "colours"}).json()
        answer = test_client.post("/ask", json={"question": "How often do workers poll?"}).json()

    assert paged["hits"][0]["pages"] == {"first": 2, "last": 2}
    assert plain["hits"][0]["pages"] is None
    assert answer["citations"][0]["pages"] == {"first": 2, "last": 2}


METRIC_LINE = re.compile(r'[a-z_]+\{[a-z]+="[^"\\]*"(,[a-z]+="[^"\\]*")*\} [0-9]+(\.[0-9]+)?')


def metrics_of(client: TestClient) -> dict[str, float]:
    """The samples of ``GET /metrics`` by series; fails on a line that is not in the format."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert response.text.endswith("\n")
    samples: dict[str, float] = {}
    for line in response.text.splitlines():
        if line.startswith(("# HELP ", "# TYPE ")):
            continue
        assert METRIC_LINE.fullmatch(line), line
        series, value = line.rsplit(" ", 1)
        assert series not in samples
        samples[series] = float(value)
    return samples


def request_counts(samples: dict[str, float]) -> dict[str, float]:
    prefix = "rag_http_request_duration_seconds_count"
    return {
        series.removeprefix(prefix): value
        for series, value in samples.items()
        if series.startswith(prefix)
    }


def test_metrics_count_requests_by_route_and_status(client: TestClient) -> None:
    assert request_counts(metrics_of(client)) == {}
    client.get("/health")
    for _ in range(2):
        client.post("/search", json={"query": QUESTION})
    client.post("/search", json={})
    client.get("/search")

    samples = metrics_of(client)
    assert request_counts(samples) == {
        '{method="GET",route="/health",status="200"}': 1,
        '{method="GET",route="/metrics",status="200"}': 1,
        '{method="GET",route="/search",status="405"}': 1,
        '{method="POST",route="/search",status="200"}': 2,
        '{method="POST",route="/search",status="422"}': 1,
    }
    stage = '{stage="retrieval",outcome="ok"}'
    assert samples[f"rag_stage_duration_seconds_count{stage}"] == 2
    in_requests = samples[
        'rag_http_request_duration_seconds_sum{method="POST",route="/search",status="200"}'
    ]
    assert 0 < samples[f"rag_stage_duration_seconds_sum{stage}"] <= in_requests


def test_metrics_labels_do_not_come_from_the_request(client: TestClient) -> None:
    client.get('/secret"path')
    client.get("/another/one")
    client.request("BREW", "/health")
    client.post("/search?token=abc", json={"query": "zebra", "filters": {"source": "giraffe"}})

    assert request_counts(metrics_of(client)) == {
        '{method="GET",route="unmatched",status="404"}': 2,
        '{method="other",route="/health",status="405"}': 1,
        '{method="POST",route="/search",status="200"}': 1,
    }
    text = client.get("/metrics").text
    assert not [word for word in ("secret", "abc", "zebra", "giraffe", "BREW") if word in text]


def test_a_body_refused_by_the_middleware_is_counted_under_its_route(index: CorpusIndex) -> None:
    client = TestClient(create_app(index, api=ApiSettings(max_body_bytes=2048)))
    client.post("/search", content=padded_search(2049))
    samples = metrics_of(client)
    assert request_counts(samples) == {'{method="POST",route="/search",status="413"}': 1}
    assert not [series for series in samples if series.startswith("rag_stage")]


def test_metrics_count_answers_by_their_citations(index: CorpusIndex) -> None:
    replies = ["Ready again [1].", "Ready again.", "Ready [1].", INSUFFICIENT_CONTEXT_ANSWER]
    client = ask_client(index, ScriptedChatModel(replies))
    for _ in replies:
        assert client.post("/ask", json={"question": QUESTION}).status_code == 200

    samples = metrics_of(client)
    assert {s: n for s, n in samples.items() if s.startswith("rag_answers")} == {
        'rag_answers_total{result="cited"}': 2,
        'rag_answers_total{result="declined"}': 1,
        'rag_answers_total{result="uncited"}': 1,
    }
    for stage in ("retrieval", "generation"):
        assert samples[f'rag_stage_duration_seconds_count{{stage="{stage}",outcome="ok"}}'] == 4


def test_failed_stages_and_unexpected_errors_are_counted(index: CorpusIndex) -> None:
    client = ask_client(index, http_model(httpx.MockTransport(_refuse)))
    assert client.post("/ask", json={"question": QUESTION}).status_code == 503
    samples = metrics_of(client)
    assert samples['rag_stage_duration_seconds_count{stage="retrieval",outcome="ok"}'] == 1
    assert samples['rag_stage_duration_seconds_count{stage="generation",outcome="error"}'] == 1
    assert not [series for series in samples if series.startswith("rag_answers")]

    broken = replace(index, retriever=_FailingRetriever(RuntimeError("secret detail")))
    client = TestClient(create_app(broken))
    assert client.post("/search", json={"query": "x"}).status_code == 500
    samples = metrics_of(client)
    assert samples['rag_stage_duration_seconds_count{stage="retrieval",outcome="error"}'] == 1
    assert request_counts(samples) == {'{method="POST",route="/search",status="500"}': 1}


def test_metrics_lose_no_update_across_threads() -> None:
    metrics = ServiceMetrics()

    def work(_: int) -> None:
        for _ in range(500):
            with metrics.time_stage("retrieval"):
                pass

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(8)))
    assert 'rag_stage_duration_seconds_count{stage="retrieval",outcome="ok"} 4000' in (
        metrics.render()
    )
