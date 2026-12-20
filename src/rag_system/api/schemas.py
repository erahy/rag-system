"""Request and response bodies of the HTTP API.

Responses name documents by their label (path relative to the corpus folder), never by the
absolute path stored in ``Document.source``.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rag_system.models import Metadata, PageRange

MAX_QUERY_CHARS = 2000
MAX_TOP_K = 50

type QueryText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUERY_CHARS)
]
type TopK = Annotated[int, Field(ge=1, le=MAX_TOP_K)]


_PAGES = "1-based pages the span is on, both included; null for formats without pages."


class _Body(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SearchRequest(_Body):
    query: QueryText
    top_k: TopK = 5
    filters: Metadata = Field(
        default_factory=dict,
        description="Exact-match conditions, all of which must hold: on the document (source, "
        "title, media_type, document_id) or on chunk metadata (for example heading_path).",
    )


class AskRequest(_Body):
    question: QueryText
    top_k: TopK | None = Field(
        default=None, description="Passages to retrieve; default from RAG_GENERATION__TOP_K."
    )
    filters: Metadata = Field(default_factory=dict, description="As in /search.")


class Passage(_Body):
    """One retrieved chunk: ``text`` is characters ``start`` to ``end`` of the document."""

    rank: int
    score: float = Field(description="Comparable only within one response.")
    chunk_id: str
    document_id: str
    source: str
    title: str | None
    start: int
    end: int
    pages: PageRange | None = Field(description=_PAGES)
    text: str
    metadata: Metadata


class SearchResponse(_Body):
    retriever: str
    hits: list[Passage]


class CitationBody(_Body):
    number: int = Field(description="The [n] marker in the answer; equals the passage's rank.")
    chunk_id: str
    document_id: str
    source: str
    start: int
    end: int
    pages: PageRange | None = Field(description=_PAGES)


class AskResponse(_Body):
    answer: str
    model: str
    retriever: str
    model_called: bool = Field(description="False when no passage was available to answer from.")
    declined: bool = Field(description="The answer says the context is insufficient.")
    uncited: bool = Field(description="Not declined, yet no valid citation: treat as unsupported.")
    citations: list[CitationBody]
    invalid_markers: list[int] = Field(description="Cited numbers that name no passage.")
    passages: list[Passage] = Field(description="What the model was shown, [1] to [n].")
    dropped_passages: int = Field(description="Retrieved passages over the context budget.")


class HealthResponse(_Body):
    status: Literal["ok"] = "ok"
    documents: int
    chunks: int
    skipped_files: int = Field(description="Corpus files that could not be loaded.")
    retriever: str
    chat_model: str | None = Field(
        description="Configured chat model, null if none (then /ask answers 503). Its server is "
        "not contacted by this check."
    )


class ErrorDetail(_Body):
    type: str
    message: str
    request_id: str | None
    fields: list[str] = Field(default_factory=list, description="Invalid request fields, if any.")


class ErrorResponse(_Body):
    error: ErrorDetail
