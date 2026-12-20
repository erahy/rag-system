"""Retrieve, assemble context, ask the chat model, and check the answer's citations."""

from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rag_system.config import GenerationSettings
from rag_system.documents import resolve_filter
from rag_system.generation.base import ChatModel
from rag_system.generation.citations import Citation, parse_citations
from rag_system.generation.context import ContextPassage, assemble_context
from rag_system.generation.prompt import (
    INSUFFICIENT_CONTEXT_ANSWER,
    build_messages,
    is_insufficient_context_answer,
)
from rag_system.models import Document
from rag_system.retrieval.base import Retriever
from rag_system.storage.base import MetadataFilter


class Answer(BaseModel):
    """A generated answer with its citations and the context it was generated from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str
    text: str
    model: str
    retriever: str
    model_called: bool = Field(
        description="False when no passage fitted the context (no hits, or the budget is too "
        "small for the first one); the answer is then the insufficient-context reply."
    )
    declined: bool = Field(description="The answer is the insufficient-context reply.")
    citations: list[Citation]
    invalid_markers: list[int] = Field(description="Cited numbers that name no passage.")
    uncited: bool = Field(description="The answer is not declined but cites no valid passage.")
    context: list[ContextPassage] = Field(description="Passages sent to the model, [1]..[n].")
    dropped: list[ContextPassage] = Field(description="Retrieved passages over the budget.")


def generate_answer(
    question: str,
    retriever: Retriever,
    chat_model: ChatModel,
    documents: Mapping[str, Document],
    settings: GenerationSettings,
    *,
    where: MetadataFilter | None = None,
    source_root: Path | None = None,
) -> Answer:
    """Answer ``question`` from the ``settings.top_k`` chunks ``retriever`` returns.

    ``documents`` maps document ids to documents (for sources and titles). ``source_root``, when
    given, makes source labels relative to it. ``where`` may also name the document fields that
    :func:`~rag_system.documents.resolve_filter` knows. When no passage fits the context budget
    the model is not called and the answer is the insufficient-context reply.

    Raises:
        ValueError: ``question`` is blank, or a hit's document is missing from ``documents``.
        GenerationError: the chat model failed (see ``rag_system.generation.errors``).
    """
    if not question.strip():
        raise ValueError("question must not be empty")
    scope = resolve_filter(where, documents, source_root=source_root)
    hits = retriever.retrieve(question, settings.top_k, scope)
    context = assemble_context(
        hits, documents, settings.context_char_budget, source_root=source_root
    )
    model_called = bool(context.passages)
    if model_called:
        text = chat_model.complete(build_messages(question, context))
    else:
        text = INSUFFICIENT_CONTEXT_ANSWER
    parsed = parse_citations(text, context.passages)
    declined = is_insufficient_context_answer(text)
    return Answer(
        question=question,
        text=text,
        model=chat_model.model_name,
        retriever=retriever.name,
        model_called=model_called,
        declined=declined,
        citations=parsed.citations,
        invalid_markers=parsed.invalid_markers,
        uncited=not declined and not parsed.citations,
        context=context.passages,
        dropped=context.dropped,
    )
