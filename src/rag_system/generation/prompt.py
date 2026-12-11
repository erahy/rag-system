"""The instructions and message layout sent to the chat model."""

from rag_system.generation.base import ChatMessage
from rag_system.generation.context import AssembledContext

INSUFFICIENT_CONTEXT_ANSWER = "I don't know based on the provided context."
"""The exact reply the model is told to give when the context does not support an answer."""

SYSTEM_PROMPT = f"""\
You answer questions using only the numbered context passages in the user's message.

Rules:
- Use only facts stated in the passages. Do not add outside knowledge or guesses.
- Cite the passage that supports each sentence with its number in square brackets, for \
example [1] or [2][3]. Cite only numbers that appear in the context.
- If the passages do not contain enough information to answer, reply with exactly: \
{INSUFFICIENT_CONTEXT_ANSWER}
- Be concise."""


def build_messages(question: str, context: AssembledContext) -> list[ChatMessage]:
    """A system message with the rules and a user message with the passages and the question."""
    user = f"Context passages:\n\n{context.text}\n\nQuestion: {question.strip()}"
    return [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=user),
    ]


def is_insufficient_context_answer(text: str) -> bool:
    """Whether ``text`` is the agreed "I don't know" reply (case, quotes and the period aside)."""
    # chr(0x2019) is the typographic apostrophe many models emit in "don't".
    normalized = text.strip().replace(chr(0x2019), "'").casefold()
    return normalized.startswith(INSUFFICIENT_CONTEXT_ANSWER.rstrip(".").casefold())
