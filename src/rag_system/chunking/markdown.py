import re
from dataclasses import dataclass

from rag_system.chunking.base import Span, build_chunks, validate_window
from rag_system.chunking.recursive import recursive_spans
from rag_system.models import Chunk, Document

HEADING_PATH_KEY = "heading_path"
HEADING_PATH_SEPARATOR = " > "

_ATX_HEADING = re.compile(r" {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*")
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


@dataclass(frozen=True)
class _Heading:
    start: int
    body_start: int
    level: int
    title: str


@dataclass(frozen=True)
class _Section:
    start: int
    end: int
    path: str
    has_body: bool
    level: int


def _closes(opening: str, candidate: str, rest_of_line: str) -> bool:
    return (
        candidate[0] == opening[0] and len(candidate) >= len(opening) and not rest_of_line.strip()
    )


def _find_headings(text: str) -> list[_Heading]:
    """ATX headings outside fenced code blocks, with their line offsets."""
    headings: list[_Heading] = []
    fence: str | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip()
        fence_match = _FENCE.match(content)
        if fence is not None:
            if fence_match and _closes(fence, fence_match.group(1), content[fence_match.end() :]):
                fence = None
        elif fence_match:
            fence = fence_match.group(1)
        else:
            heading = _ATX_HEADING.fullmatch(content)
            if heading:
                headings.append(
                    _Heading(
                        start=offset,
                        body_start=offset + len(line),
                        level=len(heading.group(1)),
                        title=heading.group(2).strip(),
                    )
                )
        offset += len(line)
    return headings


def _sections(text: str) -> list[_Section]:
    headings = _find_headings(text)
    sections: list[_Section] = []
    first_heading = headings[0].start if headings else len(text)
    if text[:first_heading].strip():
        sections.append(_Section(0, first_heading, "", has_body=True, level=0))
    stack: list[tuple[int, str]] = []
    for position, heading in enumerate(headings):
        while stack and stack[-1][0] >= heading.level:
            stack.pop()
        stack.append((heading.level, heading.title))
        end = headings[position + 1].start if position + 1 < len(headings) else len(text)
        sections.append(
            _Section(
                start=heading.start,
                end=end,
                path=HEADING_PATH_SEPARATOR.join(title for _, title in stack),
                has_body=bool(text[heading.body_start : end].strip()),
                level=heading.level,
            )
        )
    return sections


def _attach_empty_parents(sections: list[_Section]) -> list[_Section]:
    """Fold a heading with no body into its first subsection so it is not a lone chunk."""
    merged: list[_Section] = []
    pending_start: int | None = None
    for position, section in enumerate(sections):
        start = section.start if pending_start is None else pending_start
        following = sections[position + 1] if position + 1 < len(sections) else None
        if not section.has_body and following is not None and following.level > section.level:
            pending_start = start
            continue
        pending_start = None
        merged.append(_Section(start, section.end, section.path, section.has_body, section.level))
    return merged


class MarkdownChunker:
    """Splits Markdown on ATX headings and records the heading path in chunk metadata.

    Each chunk's ``metadata["heading_path"]`` is the chain of enclosing headings, for
    example ``"Install > Linux"`` (empty for text before the first heading). Sections
    longer than ``chunk_size`` are split recursively; overlap never crosses sections.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int = 0) -> None:
        validate_window(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.text
        spans: list[Span] = []
        for section in _attach_empty_parents(_sections(text)):
            spans.extend(
                recursive_spans(
                    text,
                    section.start,
                    section.end,
                    self.chunk_size,
                    self.chunk_overlap,
                    metadata={HEADING_PATH_KEY: section.path},
                )
            )
        return build_chunks(document, spans)
