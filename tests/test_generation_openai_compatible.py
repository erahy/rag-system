"""Tests for the OpenAI-compatible chat client. All HTTP goes through httpx.MockTransport."""

import json
import logging
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from rag_system.config import GenerationSettings, Settings
from rag_system.generation import (
    ChatMessage,
    ChatProviderError,
    ChatResponseError,
    OpenAICompatibleChatModel,
    build_chat_model,
)

Handler = Callable[[httpx.Request], httpx.Response]
API_KEY = "sk-test-secret-value"
MESSAGES = [
    ChatMessage(role="system", content="Answer from the context."),
    ChatMessage(role="user", content="Question?"),
]


def completion(content: object = "Answer [1].", finish_reason: str = "stop") -> dict[str, object]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }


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
        return httpx.Response(200, json=completion())


class Sleeps(list[float]):
    def __call__(self, seconds: float) -> None:
        self.append(seconds)


def make_model(
    handler: Handler, sleeps: Sleeps | None = None, **kwargs: object
) -> OpenAICompatibleChatModel:
    options: dict[str, object] = {
        "model": "llama-test",
        "base_url": "http://chat.test/v1/",
        "max_retries": 2,
    }
    options.update(kwargs)
    return OpenAICompatibleChatModel(
        transport=httpx.MockTransport(handler),
        sleep=sleeps if sleeps is not None else Sleeps(),
        **options,  # type: ignore[arg-type]
    )


def test_sends_openai_request_shape_and_returns_content() -> None:
    recorder = Recorder(httpx.Response(200, json=completion("  The answer [1].  ")))
    with make_model(recorder, api_key=SecretStr(API_KEY), temperature=0.2) as model:
        reply = model.complete(MESSAGES)

    assert reply == "The answer [1]."
    (request,) = recorder.requests
    assert request.method == "POST"
    assert str(request.url) == "http://chat.test/v1/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert json.loads(request.content) == {
        "model": "llama-test",
        "messages": [
            {"role": "system", "content": "Answer from the context."},
            {"role": "user", "content": "Question?"},
        ],
        "temperature": 0.2,
        "stream": False,
    }


def test_no_authorization_header_without_key() -> None:
    recorder = Recorder()
    make_model(recorder).complete(MESSAGES)
    assert "Authorization" not in recorder.requests[0].headers


def test_429_then_success_waits_for_retry_after() -> None:
    recorder = Recorder(httpx.Response(429, headers={"Retry-After": "2"}))
    sleeps = Sleeps()

    reply = make_model(recorder, sleeps).complete(MESSAGES)

    assert reply == "Answer [1]."
    assert len(recorder.requests) == 2
    assert sleeps == [2.0]


def test_retry_after_is_capped() -> None:
    recorder = Recorder(httpx.Response(503, headers={"Retry-After": "3600"}))
    sleeps = Sleeps()
    make_model(recorder, sleeps).complete(MESSAGES)
    assert sleeps == [30.0]


def test_transport_error_is_retried_with_exponential_backoff() -> None:
    recorder = Recorder(httpx.ConnectError("refused"), httpx.ReadTimeout("slow"))
    sleeps = Sleeps()

    assert make_model(recorder, sleeps, backoff=0.5).complete(MESSAGES) == "Answer [1]."
    assert sleeps == [0.5, 1.0]


def test_5xx_exhaustion_raises_with_status_and_detail() -> None:
    recorder = Recorder(*[httpx.Response(503, json={"error": {"message": "overloaded"}})] * 3)
    sleeps = Sleeps()

    with pytest.raises(ChatProviderError, match="HTTP 503 after 3 attempt") as caught:
        make_model(recorder, sleeps, max_retries=2).complete(MESSAGES)

    assert caught.value.status_code == 503
    assert "overloaded" in str(caught.value)
    assert len(recorder.requests) == 3
    assert len(sleeps) == 2


def test_unreachable_server_has_no_status_code() -> None:
    recorder = Recorder(*[httpx.ConnectError("refused")] * 2)

    with pytest.raises(ChatProviderError, match="failed after 2 attempt") as caught:
        make_model(recorder, max_retries=1).complete(MESSAGES)

    assert caught.value.status_code is None


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_client_errors_are_not_retried(status: int) -> None:
    recorder = Recorder(httpx.Response(status, json={"error": "bad request"}))
    sleeps = Sleeps()

    with pytest.raises(ChatProviderError) as caught:
        make_model(recorder, sleeps).complete(MESSAGES)

    assert caught.value.status_code == status
    assert len(recorder.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(200, content=b"{not json"), "invalid chat completion response"),
        (httpx.Response(200, json={"choices": []}), "invalid chat completion response"),
        (httpx.Response(200, json={"object": "list"}), "invalid chat completion response"),
        (httpx.Response(200, json={"choices": [{"text": "legacy"}]}), "invalid chat completion"),
        (httpx.Response(200, json=completion(content=None)), "content is empty"),
        (httpx.Response(200, json=completion(content="   ")), "content is empty"),
        (httpx.Response(200, json=completion(content=["parts"])), "invalid chat completion"),
        (httpx.Response(200, json=completion(finish_reason="length")), "cut off"),
    ],
)
def test_malformed_responses_are_rejected(response: httpx.Response, message: str) -> None:
    with pytest.raises(ChatResponseError, match=message):
        make_model(Recorder(response)).complete(MESSAGES)


def test_refusal_is_reported() -> None:
    body = completion(content=None)
    body["choices"][0]["message"]["refusal"] = "cannot help"  # type: ignore[index]
    with pytest.raises(ChatResponseError, match="model refused: cannot help"):
        make_model(Recorder(httpx.Response(200, json=body))).complete(MESSAGES)


def test_api_key_never_appears_in_errors_logs_or_repr(caplog: pytest.LogCaptureFixture) -> None:
    echoed = {"error": {"message": f"invalid key {API_KEY}"}}
    recorder = Recorder(httpx.Response(503), httpx.Response(401, json=echoed))
    model = make_model(recorder, api_key=SecretStr(API_KEY))

    with caplog.at_level(logging.DEBUG), pytest.raises(ChatProviderError) as caught:
        model.complete(MESSAGES)

    assert API_KEY not in str(caught.value)
    assert "invalid key **********" in str(caught.value)
    assert API_KEY not in caplog.text
    assert "retry 1/2" in caplog.text
    assert API_KEY not in repr(model)
    assert "api_key=set" in repr(model)
    assert "api_key=none" in repr(make_model(Recorder()))


def test_api_key_is_hidden_in_settings() -> None:
    settings = GenerationSettings(model="m", api_key=SecretStr(API_KEY))
    assert API_KEY not in repr(settings)
    assert API_KEY not in str(settings.model_dump())


def test_empty_messages_are_rejected() -> None:
    with pytest.raises(ValueError, match="messages"):
        make_model(Recorder()).complete([])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model": ""}, "model"),
        ({"timeout": 0}, "timeout"),
        ({"max_retries": -1}, "max_retries"),
        ({"temperature": 2.5}, "temperature"),
    ],
)
def test_invalid_construction(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_model(Recorder(), None, **kwargs)


def test_factory_builds_client_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_GENERATION__MODEL", "llama3.1:8b")
    monkeypatch.setenv("RAG_GENERATION__BASE_URL", "http://localhost:11434/v1/")
    monkeypatch.setenv("RAG_GENERATION__TOP_K", "8")

    settings = Settings(_env_file=None).generation
    model = build_chat_model(settings)

    assert isinstance(model, OpenAICompatibleChatModel)
    assert model.model_name == "llama3.1:8b"
    assert model.url == "http://localhost:11434/v1/chat/completions"
    assert settings.top_k == 8
    model.close()


def test_factory_requires_a_model_name() -> None:
    with pytest.raises(ValueError, match="RAG_GENERATION__MODEL"):
        build_chat_model(GenerationSettings(model="  "))


@pytest.mark.parametrize(
    "values",
    [
        {"base_url": "localhost:11434"},
        {"temperature": 3},
        {"context_char_budget": 0},
        {"top_k": 0},
        {"max_retries": 11},
        {"timeout": 0},
    ],
)
def test_invalid_generation_settings(values: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="validation error"):
        GenerationSettings.model_validate(values)
