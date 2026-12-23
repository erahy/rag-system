"""Tests for the OpenAI-compatible client. All HTTP goes through httpx.MockTransport."""

import json
import logging
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from rag_system.embeddings import (
    EmbeddingInputError,
    EmbeddingProviderError,
    EmbeddingResponseError,
    OpenAICompatibleEmbedder,
)

Handler = Callable[[httpx.Request], httpx.Response]
API_KEY = "sk-test-secret-value"


def vector_for(text: str, dimensions: int = 3) -> list[float]:
    return [float(len(text)), *([0.5] * (dimensions - 1))]


def embeddings_body(texts: list[str], dimensions: int = 3, reverse: bool = False) -> object:
    data = [
        {"object": "embedding", "index": index, "embedding": vector_for(text, dimensions)}
        for index, text in enumerate(texts)
    ]
    if reverse:
        data.reverse()
    return {"object": "list", "data": data, "model": "m", "usage": {"prompt_tokens": 1}}


class Recorder:
    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.requests: list[httpx.Request] = []
        self._responses = list(responses)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self._responses:
            response = self._responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json=embeddings_body(texts))


class Sleeps(list[float]):
    def __call__(self, seconds: float) -> None:
        self.append(seconds)


def make_embedder(
    handler: Handler,
    sleeps: Sleeps | None = None,
    **kwargs: object,
) -> OpenAICompatibleEmbedder:
    options: dict[str, object] = {
        "model": "text-embedding-test",
        "dimensions": 3,
        "base_url": "http://embeddings.test/v1/",
        "max_retries": 2,
    }
    options.update(kwargs)
    return OpenAICompatibleEmbedder(
        transport=httpx.MockTransport(handler),
        sleep=sleeps if sleeps is not None else Sleeps(),
        **options,  # type: ignore[arg-type]
    )


def test_sends_openai_request_shape_and_returns_vectors() -> None:
    recorder = Recorder()
    with make_embedder(recorder, api_key=SecretStr(API_KEY)) as embedder:
        vectors = embedder.embed_documents(["one", "three"])

    assert vectors == [vector_for("one"), vector_for("three")]
    (request,) = recorder.requests
    assert request.method == "POST"
    assert str(request.url) == "http://embeddings.test/v1/embeddings"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert request.headers["Content-Type"] == "application/json"
    assert json.loads(request.content) == {
        "model": "text-embedding-test",
        "input": ["one", "three"],
    }


def test_no_authorization_header_without_api_key() -> None:
    recorder = Recorder()
    make_embedder(recorder).embed_query("local server")
    assert "Authorization" not in recorder.requests[0].headers


def test_embed_query_returns_single_vector() -> None:
    assert make_embedder(Recorder()).embed_query("abcd") == vector_for("abcd")


def test_batches_requests_and_preserves_order() -> None:
    recorder = Recorder()
    texts = [f"text {'x' * i}" for i in range(7)]

    vectors = make_embedder(recorder, batch_size=3).embed_documents(texts)

    assert [json.loads(r.content)["input"] for r in recorder.requests] == [
        texts[0:3],
        texts[3:6],
        texts[6:7],
    ]
    assert vectors == [vector_for(text) for text in texts]


def test_sorts_response_items_by_index() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        return httpx.Response(200, json=embeddings_body(texts, reverse=True))

    texts = ["a", "bb", "ccc"]
    assert make_embedder(handler).embed_documents(texts) == [vector_for(t) for t in texts]


def test_empty_input_makes_no_request() -> None:
    recorder = Recorder()
    assert make_embedder(recorder).embed_documents([]) == []
    assert recorder.requests == []


def test_blank_text_is_rejected_before_any_request() -> None:
    recorder = Recorder()
    with pytest.raises(EmbeddingInputError):
        make_embedder(recorder).embed_documents(["fine", " "])
    assert recorder.requests == []


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_retries_retryable_status_then_succeeds(status: int) -> None:
    recorder = Recorder(httpx.Response(status), httpx.Response(status))
    sleeps = Sleeps()

    vectors = make_embedder(recorder, sleeps, backoff=0.5).embed_documents(["retry me"])

    assert vectors == [vector_for("retry me")]
    assert len(recorder.requests) == 3
    assert sleeps == [0.5, 1.0]


def test_retry_after_header_overrides_backoff() -> None:
    recorder = Recorder(httpx.Response(429, headers={"Retry-After": "2"}))
    sleeps = Sleeps()
    make_embedder(recorder, sleeps).embed_query("x")
    assert sleeps == [2.0]


def test_backoff_is_capped() -> None:
    recorder = Recorder(httpx.Response(503, headers={"Retry-After": "3600"}))
    sleeps = Sleeps()
    make_embedder(recorder, sleeps).embed_query("x")
    assert sleeps == [30.0]


def test_gives_up_after_max_retries_with_status() -> None:
    recorder = Recorder(*[httpx.Response(503, json={"error": {"message": "overloaded"}})] * 3)
    sleeps = Sleeps()

    with pytest.raises(EmbeddingProviderError, match="HTTP 503 after 3 attempt") as caught:
        make_embedder(recorder, sleeps, max_retries=2).embed_query("x")

    assert caught.value.status_code == 503
    assert "overloaded" in str(caught.value)
    assert len(recorder.requests) == 3
    assert len(sleeps) == 2


@pytest.mark.parametrize(
    ("status", "body", "detail"),
    [
        (400, {"error": {"message": "input too long"}}, "input too long"),
        (401, {"error": "invalid api key"}, "invalid api key"),
        (404, "model not found", "model not found"),
    ],
)
def test_client_errors_are_not_retried(status: int, body: object, detail: str) -> None:
    response = (
        httpx.Response(status, text=body)
        if isinstance(body, str)
        else httpx.Response(status, json=body)
    )
    recorder = Recorder(response)
    sleeps = Sleeps()

    with pytest.raises(EmbeddingProviderError, match=detail) as caught:
        make_embedder(recorder, sleeps).embed_query("x")

    assert caught.value.status_code == status
    assert len(recorder.requests) == 1
    assert sleeps == []


def test_transport_errors_are_retried() -> None:
    recorder = Recorder(httpx.ConnectError("refused"), httpx.ReadTimeout("slow"))
    assert make_embedder(recorder).embed_query("x") == vector_for("x")
    assert len(recorder.requests) == 3


def test_transport_error_after_retries_has_no_status() -> None:
    recorder = Recorder(*[httpx.ConnectError("refused")] * 2)

    with pytest.raises(EmbeddingProviderError, match="ConnectError") as caught:
        make_embedder(recorder, max_retries=1).embed_query("x")

    assert caught.value.status_code is None
    assert isinstance(caught.value.__cause__, httpx.ConnectError)


def test_zero_retries_fails_on_first_error() -> None:
    recorder = Recorder(httpx.Response(500))
    with pytest.raises(EmbeddingProviderError):
        make_embedder(recorder, max_retries=0).embed_query("x")
    assert len(recorder.requests) == 1


def respond_with(body: object) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, bytes):
            return httpx.Response(200, content=body)
        return httpx.Response(200, json=body)

    return handler


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"not json", "invalid embeddings response"),
        ({"unexpected": []}, "invalid embeddings response"),
        ({"data": [{"index": 0, "embedding": ["1", 2, 3]}]}, "invalid embeddings response"),
        ({"data": [{"index": 0, "embedding": [True, 0.0, 0.0]}]}, "invalid embeddings response"),
        ({"data": [{"index": "0", "embedding": [1, 2, 3]}]}, "invalid embeddings response"),
        ({"data": []}, "expected 1 embeddings, got 0"),
        (
            {"data": [{"index": 0, "embedding": [1, 2, 3]}, {"index": 1, "embedding": [1, 2, 3]}]},
            "expected 1 embeddings, got 2",
        ),
        ({"data": [{"index": 1, "embedding": [1, 2, 3]}]}, "do not cover"),
        ({"data": [{"index": 0, "embedding": [1, 2]}]}, "has 2 dimensions, expected 3"),
    ],
)
def test_invalid_responses_raise_response_error(body: object, message: str) -> None:
    with pytest.raises(EmbeddingResponseError, match=message):
        make_embedder(respond_with(body)).embed_query("x")


def test_non_finite_values_are_rejected() -> None:
    handler = respond_with(b'{"data": [{"index": 0, "embedding": [NaN, 0.0, 0.0]}]}')
    with pytest.raises(EmbeddingResponseError):
        make_embedder(handler).embed_query("x")


def test_duplicate_indices_are_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        item = {"index": 0, "embedding": [1.0, 2.0, 3.0]}
        return httpx.Response(200, json={"data": [item, item]})

    with pytest.raises(EmbeddingResponseError, match="do not cover"):
        make_embedder(handler).embed_documents(["a", "b"])


def test_api_key_never_appears_in_errors_logs_or_repr(caplog: pytest.LogCaptureFixture) -> None:
    recorder = Recorder(httpx.Response(503), httpx.Response(401, json={"error": "denied"}))
    embedder = make_embedder(recorder, api_key=SecretStr(API_KEY))

    with caplog.at_level(logging.DEBUG), pytest.raises(EmbeddingProviderError) as caught:
        embedder.embed_query("x")

    assert API_KEY not in str(caught.value)
    assert API_KEY not in caplog.text
    assert API_KEY not in repr(embedder)
    assert "retry 1/2" in caplog.text


def test_timeout_is_applied_to_requests() -> None:
    seen: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json=embeddings_body(json.loads(request.content)["input"]))

    make_embedder(handler, timeout=7.5).embed_query("x")
    assert seen == [{"connect": 7.5, "read": 7.5, "write": 7.5, "pool": 7.5}]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model": ""}, "model"),
        ({"dimensions": 0}, "dimensions"),
        ({"batch_size": 0}, "batch_size"),
        ({"max_retries": -1}, "max_retries"),
    ],
)
def test_invalid_constructor_arguments(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_embedder(Recorder(), **kwargs)


def test_prefixes_are_sent_in_front_of_queries_and_documents() -> None:
    recorder = Recorder()
    with make_embedder(recorder, query_prefix="query: ", document_prefix="passage: ") as embedder:
        embedder.embed_documents(["one", "two"])
        embedder.embed_query("three")

    documents, query = (json.loads(request.content) for request in recorder.requests)
    assert documents == {"model": "text-embedding-test", "input": ["passage: one", "passage: two"]}
    assert query == {"model": "text-embedding-test", "input": ["query: three"]}


def test_blank_text_is_refused_even_with_a_prefix() -> None:
    recorder = Recorder()
    embedder = make_embedder(recorder, query_prefix="query: ", document_prefix="passage: ")
    with pytest.raises(EmbeddingInputError, match="empty or whitespace-only"):
        embedder.embed_query("  ")
    with pytest.raises(EmbeddingInputError, match="position 1"):
        embedder.embed_documents(["one", ""])
    assert recorder.requests == []


@pytest.mark.parametrize(
    ("query_prefix", "document_prefix", "name"),
    [
        ("", "", "text-embedding-test"),
        (
            "query: ",
            "passage: ",
            "text-embedding-test[query='query: ',document='passage: ']",
        ),
        ("query: ", "", "text-embedding-test[query='query: ',document='']"),
        ("", "a\nb", "text-embedding-test[query='',document='a\\nb']"),
    ],
)
def test_model_name_tells_embedders_with_other_prefixes_apart(
    query_prefix: str, document_prefix: str, name: str
) -> None:
    embedder = make_embedder(Recorder(), query_prefix=query_prefix, document_prefix=document_prefix)
    assert embedder.model_name == name
