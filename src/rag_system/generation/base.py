"""The contract every chat model implements."""

from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

type Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Role
    content: str


class ChatModel(Protocol):
    """Turns a conversation into the assistant's next reply.

    ``complete`` returns the reply text, stripped and never empty; anything else is an error
    (:class:`~rag_system.generation.errors.GenerationError`). Synchronous, like ``Embedder``
    (see ADR 0007).
    """

    @property
    def model_name(self) -> str: ...

    def complete(self, messages: Sequence[ChatMessage]) -> str: ...
