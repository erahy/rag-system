from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol

from rag_system.models import Chunk, Document, Metadata


class Chunker(Protocol):
    def chunk(self, document: Document) -> list[Chunk]: ...


@dataclass(frozen=True)
class Span:
    """Half-open character range ``[start, end)`` into a document's text."""

    start: int
    end: int
    metadata: Metadata = field(default_factory=dict)

    def __len__(self) -> int:
        return self.end - self.start


def validate_window(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            f"chunk_overlap must be >= 0 and < chunk_size ({chunk_size}), got {chunk_overlap}"
        )


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink ``[start, end)`` so it neither starts nor ends with whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def build_chunks(document: Document, spans: Iterable[Span]) -> list[Chunk]:
    """Trim spans (given in increasing start order) and number the survivors consecutively.

    Trimming can make neighbouring spans collapse onto each other, so a span that is empty
    or contained in the previous one is dropped, and one that starts where the previous
    one starts replaces it. Chunk starts and ends are therefore strictly increasing.
    """
    kept: list[Span] = []
    for span in spans:
        start, end = trim_span(document.text, span.start, span.end)
        if start == end:
            continue
        if kept and end <= kept[-1].end:
            continue
        trimmed = Span(start, end, span.metadata)
        if kept and start == kept[-1].start:
            kept[-1] = trimmed
        else:
            kept.append(trimmed)
    return [
        Chunk.from_span(document, index=index, start=s.start, end=s.end, metadata=s.metadata)
        for index, s in enumerate(kept)
    ]
