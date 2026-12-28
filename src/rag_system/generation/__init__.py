"""Answer generation with citations behind one ``ChatModel`` protocol."""

from rag_system.generation.base import ChatMessage, ChatModel
from rag_system.generation.citations import Citation, ParsedCitations, find_markers, parse_citations
from rag_system.generation.context import (
    AssembledContext,
    ContextPassage,
    assemble_context,
    build_passages,
)
from rag_system.generation.errors import (
    ChatProviderError,
    ChatResponseError,
    GenerationError,
    ScriptExhaustedError,
)
from rag_system.generation.factory import build_chat_model, build_judge_model
from rag_system.generation.openai_compatible import OpenAICompatibleChatModel
from rag_system.generation.pipeline import Answer, generate_answer
from rag_system.generation.prompt import (
    INSUFFICIENT_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
    build_messages,
    is_insufficient_context_answer,
)
from rag_system.generation.scripted import ScriptedChatModel

__all__ = [
    "INSUFFICIENT_CONTEXT_ANSWER",
    "SYSTEM_PROMPT",
    "Answer",
    "AssembledContext",
    "ChatMessage",
    "ChatModel",
    "ChatProviderError",
    "ChatResponseError",
    "Citation",
    "ContextPassage",
    "GenerationError",
    "OpenAICompatibleChatModel",
    "ParsedCitations",
    "ScriptExhaustedError",
    "ScriptedChatModel",
    "assemble_context",
    "build_chat_model",
    "build_judge_model",
    "build_messages",
    "build_passages",
    "find_markers",
    "generate_answer",
    "is_insufficient_context_answer",
    "parse_citations",
]
