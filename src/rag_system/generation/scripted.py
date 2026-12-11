"""A deterministic stand-in for a chat model. It is NOT a language model.

``ScriptedChatModel`` replays replies written in advance, in order, whatever it is asked. It
exists so the generation pipeline (context assembly, prompt, citation parsing) can be tested and
demonstrated without a model server. Its "answers" say nothing about answer quality.
"""

from collections.abc import Sequence

from rag_system.generation.base import ChatMessage
from rag_system.generation.errors import ScriptExhaustedError


class ScriptedChatModel:
    """Test double: returns ``replies`` one per call and records every conversation it got."""

    def __init__(self, replies: Sequence[str], *, model_name: str = "scripted-test-double") -> None:
        if any(not reply.strip() for reply in replies):
            raise ValueError("scripted replies must not be empty")
        self._replies = list(replies)
        self._model_name = model_name
        self.calls: list[list[ChatMessage]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        self.calls.append(list(messages))
        if len(self.calls) > len(self._replies):
            raise ScriptExhaustedError(
                f"scripted chat model has {len(self._replies)} replies; call {len(self.calls)} "
                "has none"
            )
        return self._replies[len(self.calls) - 1].strip()
