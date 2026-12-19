"""Citation parsing: ``[n]`` markers in an answer are mapped back to exact document spans."""

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from rag_system.generation.context import ContextPassage
from rag_system.models import PageRange

_MARKER = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")


class Citation(BaseModel):
    """A passage the answer cites. ``document.text[start:end]`` is exactly the cited chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    number: int = Field(ge=1)
    chunk_id: str
    document_id: str
    source: str
    label: str
    start: int = Field(ge=0)
    end: int
    pages: PageRange | None = None


class ParsedCitations(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    citations: list[Citation] = Field(description="Valid markers, once each, in first-use order.")
    invalid_markers: list[int] = Field(
        description="Numbers that name no passage, once each, in first-use order."
    )


def find_markers(text: str) -> list[int]:
    """Every cited number in order of appearance, duplicates included.

    ``[2]``, ``[2][3]`` and ``[2, 3]`` are recognised; other bracketed text is not a marker.
    """
    return [int(number) for match in _MARKER.finditer(text) for number in match.group(1).split(",")]


def parse_citations(text: str, passages: Sequence[ContextPassage]) -> ParsedCitations:
    """Map the markers in ``text`` to ``passages`` (numbered ``1..n`` by rank).

    A number outside ``1..n`` is reported in ``invalid_markers`` rather than dropped, so an answer
    citing a passage the model never saw is visible to the caller.
    """
    by_number = {passage.rank: passage for passage in passages}
    citations: dict[int, Citation] = {}
    invalid: dict[int, None] = {}
    for number in find_markers(text):
        passage = by_number.get(number)
        if passage is None:
            invalid.setdefault(number, None)
        elif number not in citations:
            chunk = passage.chunk
            citations[number] = Citation(
                number=number,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                source=passage.source,
                label=passage.label,
                start=chunk.start,
                end=chunk.end,
                pages=passage.pages,
            )
    return ParsedCitations(citations=list(citations.values()), invalid_markers=list(invalid))
