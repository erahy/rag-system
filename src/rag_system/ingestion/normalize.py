"""Pure text-normalization functions applied to every loaded document.

Chunk offsets refer to the output of :func:`normalize_text`, so these rules define the
coordinate system used for citations. Changing them changes document ids.
"""

import re
import unicodedata

_LINE_BREAKS = re.compile(r"\r\n|[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")
_INTERNAL_SPACE_RUN = re.compile(r"(?<=\S)[ \t]+(?=\S)")
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")
_KEPT_CONTROLS = frozenset("\n\t")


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
    text = normalize_unicode(text)
    text = normalize_line_endings(text)
    text = strip_control_chars(text)
    text = collapse_spaces(text)
    text = collapse_blank_lines(text)
    return text.strip()
