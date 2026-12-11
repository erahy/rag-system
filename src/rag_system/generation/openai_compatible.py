"""Client for OpenAI-compatible ``POST {base_url}/chat/completions`` endpoints.

The same request shape is served by OpenAI and by local servers such as Ollama, vLLM and
LM Studio. One ``complete`` call sends the messages with ``stream: false`` and returns the first
choice's message content.

- HTTP 429, 5xx and transport errors (connection failures, timeouts) are retried
  ``max_retries`` times with exponential backoff, or the server's ``Retry-After``, capped at
  30 seconds; then :class:`ChatProviderError`. Any other error status fails at once.
- The response is validated: it must have at least one choice whose message content is a
  non-empty string, and it must not have been cut off (``finish_reason == "length"``), because a
  truncated answer can lose its citations. Otherwise :class:`ChatResponseError`.

The API key is optional, sent only in the ``Authorization`` header, and never logged, put into
an error message or shown by ``repr``.
"""

import logging
import time
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from rag_system._http import backoff_delay, error_detail, is_retryable, retry_after
from rag_system.generation.base import ChatMessage
from rag_system.generation.errors import ChatProviderError, ChatResponseError

logger = logging.getLogger(__name__)


class _ReplyMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content: str | None = None
    refusal: str | None = None


class _Choice(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: _ReplyMessage
    finish_reason: str | None = None


class _ChatResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    choices: list[_Choice] = Field(min_length=1)


class OpenAICompatibleChatModel:
    """Retrying chat-completions client. Use as a context manager or call ``close()``."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: SecretStr | None = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 2,
        backoff: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model:
            raise ValueError("model must not be empty")
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if not 0 <= temperature <= 2:
            raise ValueError(f"temperature must be between 0 and 2, got {temperature}")
        self._model = model
        self._api_key = api_key
        self._temperature = temperature
        self._max_retries = max_retries
        self._backoff = backoff
        self._sleep = sleep
        headers = {"Accept": "application/json"}
        if api_key is not None:
            headers["Authorization"] = f"Bearer {api_key.get_secret_value()}"
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._client = httpx.Client(headers=headers, timeout=timeout, transport=transport)

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def url(self) -> str:
        return self._url

    def __repr__(self) -> str:
        key = "set" if self._api_key is not None else "none"
        return f"OpenAICompatibleChatModel(model={self._model!r}, url={self._url!r}, api_key={key})"

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        if not messages:
            raise ValueError("messages must not be empty")
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [message.model_dump() for message in messages],
            "temperature": self._temperature,
            "stream": False,
        }
        return self._parse(self._post_with_retries(payload))

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _post_with_retries(self, payload: dict[str, object]) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = self._client.post(self._url, json=payload)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise ChatProviderError(
                        f"request to {self._url} failed after {attempt + 1} attempt(s): "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                self._wait(attempt, None, type(exc).__name__)
                attempt += 1
                continue
            if response.is_success:
                return response
            if not is_retryable(response.status_code) or attempt >= self._max_retries:
                raise ChatProviderError(
                    f"{self._url} returned HTTP {response.status_code} after {attempt + 1} "
                    f"attempt(s): {error_detail(response, self._api_key)}",
                    status_code=response.status_code,
                )
            self._wait(attempt, retry_after(response), f"HTTP {response.status_code}")
            attempt += 1

    def _wait(self, attempt: int, server_delay: float | None, reason: str) -> None:
        delay = backoff_delay(attempt, self._backoff, server_delay)
        logger.warning(
            "chat request to model %s failed (%s); retry %d/%d in %.2fs",
            self._model,
            reason,
            attempt + 1,
            self._max_retries,
            delay,
        )
        self._sleep(delay)

    def _parse(self, response: httpx.Response) -> str:
        try:
            parsed = _ChatResponse.model_validate_json(response.content)
        except ValidationError as exc:
            first = exc.errors()[0]
            raise ChatResponseError(
                f"invalid chat completion response: {exc.error_count()} validation error(s); "
                f"first: {first['msg']} at {first['loc']}"
            ) from exc
        choice = parsed.choices[0]
        content = (choice.message.content or "").strip()
        if not content:
            if choice.message.refusal:
                raise ChatResponseError(f"model refused: {choice.message.refusal[:300]}")
            raise ChatResponseError("chat completion message content is empty")
        if choice.finish_reason == "length":
            raise ChatResponseError(
                "chat completion was cut off (finish_reason=length); citations may be missing"
            )
        return content
