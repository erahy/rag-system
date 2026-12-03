import re

from rag_system.chunking.base import Span, build_chunks, validate_window
from rag_system.models import Chunk, Document, Metadata

SEPARATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n{2,}"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r"\s+"),
)
"""Split points from coarsest to finest: paragraph, line, sentence, word."""


def _split_at(text: str, start: int, end: int, separator: re.Pattern[str]) -> list[tuple[int, int]]:
    """Partition ``[start, end)`` after each separator match (separators stay with the left)."""
    pieces: list[tuple[int, int]] = []
    cursor = start
    for match in separator.finditer(text, start, end):
        if match.end() >= end:
            break
        pieces.append((cursor, match.end()))
        cursor = match.end()
    pieces.append((cursor, end))
    return pieces


def _atoms(text: str, start: int, end: int, chunk_size: int, level: int) -> list[tuple[int, int]]:
    """Partition ``[start, end)`` into contiguous pieces no longer than ``chunk_size``."""
    if end - start <= chunk_size:
        return [(start, end)]
    if level == len(SEPARATORS):
        return [(s, min(s + chunk_size, end)) for s in range(start, end, chunk_size)]
    pieces = _split_at(text, start, end, SEPARATORS[level])
    atoms: list[tuple[int, int]] = []
    for piece_start, piece_end in pieces:
        atoms.extend(_atoms(text, piece_start, piece_end, chunk_size, level + 1))
    return atoms


def _merge(atoms: list[tuple[int, int]], chunk_size: int, chunk_overlap: int) -> list[Span]:
    """Pack neighbouring atoms into windows of at most ``chunk_size`` characters.

    Each new window starts with the trailing atoms of the previous one that fit within
    ``chunk_overlap`` characters, so overlap is made of whole atoms and may be shorter
    than requested (or zero) when atoms are large.
    """
    spans: list[Span] = []
    first = 0
    while first < len(atoms):
        last = first
        while last + 1 < len(atoms) and atoms[last + 1][1] - atoms[first][0] <= chunk_size:
            last += 1
        spans.append(Span(atoms[first][0], atoms[last][1]))
        if last == len(atoms) - 1:
            break
        next_first = last + 1
        window_end = atoms[last][1]
        following_end = atoms[last + 1][1]
        for candidate in range(last, first, -1):
            candidate_start = atoms[candidate][0]
            if (
                window_end - candidate_start > chunk_overlap
                or following_end - candidate_start > chunk_size
            ):
                break
            next_first = candidate
        first = next_first
    return spans


def recursive_spans(
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    chunk_overlap: int,
    metadata: Metadata | None = None,
) -> list[Span]:
    """Split ``text[start:end]`` into spans of at most ``chunk_size`` characters."""
    if start >= end:
        return []
    atoms = _atoms(text, start, end, chunk_size, level=0)
    return [
        Span(span.start, span.end, dict(metadata or {}))
        for span in _merge(atoms, chunk_size, chunk_overlap)
    ]


class RecursiveChunker:
    """Splits on paragraphs, then lines, sentences and words, only as far as needed.

    No chunk exceeds ``chunk_size``. A single word longer than ``chunk_size`` is cut into
    fixed-size pieces.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int = 0) -> None:
        validate_window(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, document: Document) -> list[Chunk]:
        spans = recursive_spans(
            document.text, 0, len(document.text), self.chunk_size, self.chunk_overlap
        )
        return build_chunks(document, spans)
