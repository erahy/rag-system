"""Pure text-normalization functions applied to every loaded document.

Chunk offsets refer to the output of :func:`normalize_text`, so these rules define the
coordinate system used for citations. Changing them changes document ids.
"""

import re
import unicodedata
from collections.abc import Sequence

_LINE_BREAKS = re.compile(r"\r\n|[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")
_INTERNAL_SPACE_RUN = re.compile(r"(?<=\S)[ \t]+(?=\S)")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")
_KEPT_CONTROLS = frozenset("\n\t")
_PAGE_BREAK = "\n\n"


def normalize_unicode(text: str) -> str:
    """Apply NFKC (compatibility characters such as ligatures and full-width forms)."""
    return unicodedata.normalize("NFKC", text)


def normalize_line_endings(text: str) -> str:
    """Convert CRLF, CR and other Unicode line or page separators to ``\\n``."""
    return _LINE_BREAKS.sub("\n", text)


def strip_control_chars(text: str) -> str:
    """Remove control (Cc) and format (Cf) characters, keeping newlines and tabs."""
    return "".join(
        char
        for char in text
        if char in _KEPT_CONTROLS or unicodedata.category(char) not in {"Cc", "Cf"}
    )


def collapse_spaces(text: str) -> str:
    """Collapse runs of spaces and tabs between words and drop trailing line whitespace.

    Leading indentation is preserved because it carries structure in Markdown and code.
    """
    return _INTERNAL_SPACE_RUN.sub(" ", _TRAILING_SPACE.sub("", text))


def collapse_blank_lines(text: str) -> str:
    """Reduce any run of more than one blank line to a single blank line."""
    return _EXCESS_BLANK_LINES.sub("\n\n", text)


def normalize_text(text: str) -> str:
    """Run the full normalization pipeline. The result is stable under re-normalization."""
    return _normalize_unstripped(text).strip()


def normalize_pages(pages: Sequence[str]) -> tuple[str, tuple[int, ...]]:
    """Normalize ``pages`` joined by blank lines, and say where each page starts in the result.

    The text is the one :func:`normalize_text` gives for the joined pages, so document and chunk
    ids do not depend on which function was used. A page that is empty after normalization gets
    the start of the next page with text (the end of the text if there is none).
    """
    bodies: list[str] = []
    starts: list[int] = []
    length = 0
    waiting = 0
    for page in pages:
        # Only the first page with text loses its indentation, as in normalize_text.
        body = _normalize_unstripped(page).strip("\n") if bodies else normalize_text(page)
        if not body.strip():
            waiting += 1
            continue
        start = length + len(_PAGE_BREAK) if bodies else 0
        starts += [start] * (waiting + 1)
        waiting = 0
        bodies.append(body)
        length = start + len(body)
    text = _PAGE_BREAK.join(bodies).rstrip()
    return text, (*starts, *[len(text)] * waiting)


def _normalize_unstripped(text: str) -> str:
    text = normalize_unicode(text)
    text = normalize_line_endings(text)
    text = strip_control_chars(text)
    text = collapse_spaces(text)
    return collapse_blank_lines(text)
