"""Format-specific loaders. Each returns raw extracted text plus format metadata.

Loaders do not normalize; :mod:`rag_system.ingestion.pipeline` does that once for every
format so all documents share one offset coordinate system.
"""

import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol

from pypdf import PdfReader

from rag_system.ingestion.errors import DocumentLoadError
from rag_system.models import Metadata


@dataclass(frozen=True)
class ExtractedText:
    """What a loader read. ``pages`` is set only for formats with pages: ``text`` page by page,
    empty pages included, so positions in the tuple are page numbers."""

    text: str
    metadata: Metadata = field(default_factory=dict)
    pages: tuple[str, ...] = ()


class Loader(Protocol):
    @property
    def media_type(self) -> str: ...

    def load(self, path: Path) -> ExtractedText: ...


def read_utf8(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DocumentLoadError(path, f"cannot read file: {exc.strerror or exc}") from exc
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(
            path, f"not valid UTF-8 (byte offset {exc.start}); re-save the file as UTF-8"
        ) from exc


class TextLoader:
    media_type = "text/plain"

    def load(self, path: Path) -> ExtractedText:
        return ExtractedText(read_utf8(path))


_ATX_H1 = re.compile(r" {0,3}#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*")


class MarkdownLoader:
    """Keeps Markdown syntax intact so the markdown chunker can see headings.

    The title is taken from an H1 only when it is the first non-blank line.
    """

    media_type = "text/markdown"

    def load(self, path: Path) -> ExtractedText:
        text = read_utf8(path)
        metadata: Metadata = {}
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        match = _ATX_H1.fullmatch(first_line)
        if match:
            metadata["title"] = match.group(1).strip()
        return ExtractedText(text, metadata)


_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "template", "svg"})
_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "body", "caption", "dd", "details",
        "dialog", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
        "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "html", "li", "main", "nav",
        "ol", "p", "pre", "section", "summary", "table", "tbody", "td", "tfoot", "th",
        "thead", "tr", "ul",
    }
)  # fmt: skip
_WHITESPACE_RUN = re.compile(r"\s+")


class _HtmlTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._pre_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []

    @property
    def title(self) -> str | None:
        title = _WHITESPACE_RUN.sub(" ", "".join(self._title_parts)).strip()
        return title or None

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag in _SKIPPED_TAGS:
            self._skip_depth += 1
        elif tag == "br":
            self._line_break()
        elif tag in _BLOCK_TAGS:
            self._paragraph_break()
            if tag == "pre":
                self._pre_depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "br":
            self._line_break()
        elif tag in _BLOCK_TAGS:
            self._paragraph_break()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag in _SKIPPED_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in _BLOCK_TAGS:
            if tag == "pre":
                self._pre_depth = max(0, self._pre_depth - 1)
            self._paragraph_break()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
            return
        if self._skip_depth:
            return
        if self._pre_depth:
            self._parts.append(data)
            return
        collapsed = _WHITESPACE_RUN.sub(" ", data)
        if self._at_line_start():
            collapsed = collapsed.lstrip(" ")
        if collapsed:
            self._parts.append(collapsed)

    def _at_line_start(self) -> bool:
        for part in reversed(self._parts):
            if part:
                return part.endswith("\n")
        return True

    def _line_break(self) -> None:
        if self._skip_depth:
            return
        self._rstrip_spaces()
        self._parts.append("\n")

    def _paragraph_break(self) -> None:
        if self._skip_depth:
            return
        self._rstrip_spaces()
        self._parts.append("\n\n")

    def _rstrip_spaces(self) -> None:
        if self._parts and not self._pre_depth:
            self._parts[-1] = self._parts[-1].rstrip(" ")


class HtmlLoader:
    """Extracts visible text; block elements become paragraph breaks, ``<title>`` is metadata."""

    media_type = "text/html"

    def load(self, path: Path) -> ExtractedText:
        extractor = _HtmlTextExtractor()
        extractor.feed(read_utf8(path))
        extractor.close()
        metadata: Metadata = {}
        if extractor.title:
            metadata["title"] = extractor.title
        return ExtractedText(extractor.text, metadata)


class PdfLoader:
    """Extracts the text layer with pypdf. Scanned PDFs without a text layer yield no text."""

    media_type = "application/pdf"

    def load(self, path: Path) -> ExtractedText:
        try:
            reader = PdfReader(path)
            if reader.is_encrypted:
                raise DocumentLoadError(path, "encrypted PDFs are not supported")
            pages = [page.extract_text() for page in reader.pages]
            info_title = reader.metadata.title if reader.metadata else None
        except DocumentLoadError:
            raise
        except Exception as exc:
            raise DocumentLoadError(path, f"cannot parse PDF: {exc}") from exc
        metadata: Metadata = {"page_count": len(pages)}
        if info_title and info_title.strip():
            metadata["title"] = info_title.strip()
        return ExtractedText("\n\n".join(pages), metadata, tuple(pages))
