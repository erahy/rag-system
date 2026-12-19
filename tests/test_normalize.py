import pytest

from rag_system.ingestion.normalize import (
    collapse_blank_lines,
    collapse_spaces,
    normalize_line_endings,
    normalize_pages,
    normalize_text,
    normalize_unicode,
    strip_control_chars,
)

LINE_SEPARATOR = chr(0x2028)
PARAGRAPH_SEPARATOR = chr(0x2029)


def test_normalize_unicode_applies_nfkc() -> None:
    assert normalize_unicode("\N{LATIN SMALL LIGATURE FI}le") == "file"
    assert normalize_unicode("\N{FULLWIDTH LATIN CAPITAL LETTER A}") == "A"
    assert normalize_unicode("a\N{NO-BREAK SPACE}b") == "a b"
    assert normalize_unicode("e\N{COMBINING ACUTE ACCENT}") == "\N{LATIN SMALL LETTER E WITH ACUTE}"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a\r\nb", "a\nb"),
        ("a\rb", "a\nb"),
        ("a\r\n\r\nb", "a\n\nb"),
        (f"a{LINE_SEPARATOR}b{PARAGRAPH_SEPARATOR}c", "a\nb\nc"),
        ("page1\x0cpage2", "page1\npage2"),
    ],
)
def test_normalize_line_endings(raw: str, expected: str) -> None:
    assert normalize_line_endings(raw) == expected


def test_strip_control_chars_keeps_newlines_and_tabs() -> None:
    raw = "a\x00b\x07c\td\ne\x1b\N{ZERO WIDTH SPACE}f\N{SOFT HYPHEN}g\N{ZERO WIDTH NO-BREAK SPACE}"
    assert strip_control_chars(raw) == "abc\td\nefg"


def test_collapse_spaces_keeps_indentation_and_drops_trailing_whitespace() -> None:
    raw = "word   word\t\tword  \n    indented   text\t \n\t\ttabbed"
    assert collapse_spaces(raw) == "word word word\n    indented text\n\t\ttabbed"


def test_collapse_blank_lines() -> None:
    assert collapse_blank_lines("a\n\n\n\nb\n\nc\nd") == "a\n\nb\n\nc\nd"


def test_normalize_text_full_pipeline() -> None:
    raw = (
        "\N{ZERO WIDTH NO-BREAK SPACE}  Title\r\n\r\n\r\n\r\n"
        "Body  text\x00 here.  \r\n   \r\n\r\nEnd\n\n"
    )
    assert normalize_text(raw) == "Title\n\nBody text here.\n\nEnd"


@pytest.mark.parametrize("raw", ["", "   ", "\n\n\t\n", "\x00\x01"])
def test_normalize_text_of_blank_input_is_empty(raw: str) -> None:
    assert normalize_text(raw) == ""


@pytest.mark.parametrize(
    "raw",
    [
        "a\r\n\r\n\r\nb   c\t\td",
        "  lead\n\n\n\n  x  \n\N{LATIN SMALL LIGATURE FI}",
        f"x{LINE_SEPARATOR}{LINE_SEPARATOR}{LINE_SEPARATOR}y\x0c\x0cz",
    ],
)
def test_normalize_text_is_idempotent(raw: str) -> None:
    once = normalize_text(raw)
    assert normalize_text(once) == once


@pytest.mark.parametrize(
    ("pages", "text", "starts"),
    [
        (["one", "two"], "one\n\ntwo", (0, 5)),
        (["one  \n\n\n", "\r\n\r\ntwo\x00"], "one\n\ntwo", (0, 5)),
        (["one", "    indented\ntwo"], "one\n\n    indented\ntwo", (0, 5)),
        (["  one", "two "], "one\n\ntwo", (0, 5)),
        (["", " \n ", "three"], "three", (0, 0, 0)),
        (["one", "", "three"], "one\n\nthree", (0, 5, 5)),
        (["one", "two", "", " "], "one\n\ntwo", (0, 5, 8, 8)),
        (["", "\n"], "", (0, 0)),
        ([], "", ()),
    ],
)
def test_normalize_pages_says_where_each_page_starts(
    pages: list[str], text: str, starts: tuple[int, ...]
) -> None:
    assert normalize_pages(pages) == (text, starts)
    # The same text as without page tracking, so document and chunk ids stay what they were.
    assert normalize_text("\n\n".join(pages)) == text
