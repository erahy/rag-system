from pathlib import Path

import pytest

from rag_system.ingestion import (
    DocumentLoadError,
    EmptyDocumentError,
    ExtractedText,
    LoaderRegistry,
    UnsupportedFormatError,
    default_registry,
    load_document,
)
from rag_system.ingestion.loaders import HtmlLoader, TextLoader
from rag_system.models import PageRange
from tests.pdf_builder import (
    SAMPLE_PDF_PATH,
    SAMPLE_PDF_TITLE,
    build_sample_pdf,
    build_text_pdf,
)


def test_text_loader_normalizes(fixtures_dir: Path) -> None:
    document = load_document(fixtures_dir / "plain.txt")

    assert document.media_type == "text/plain"
    assert document.source == (fixtures_dir / "plain.txt").resolve().as_posix()
    assert "\n\n\n" not in document.text
    assert "together. Exact offsets" in document.text
    assert document.text.startswith("Retrieval-augmented")
    assert document.text.endswith("its source.")


def test_text_loader_strips_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfhello")
    assert load_document(path).text == "hello"


def test_crlf_and_lf_files_produce_the_same_document_text(tmp_path: Path) -> None:
    (tmp_path / "lf.txt").write_bytes(b"one\n\ntwo\n")
    (tmp_path / "crlf.txt").write_bytes(b"one\r\n\r\ntwo\r\n")
    assert load_document(tmp_path / "lf.txt").text == load_document(tmp_path / "crlf.txt").text


def test_markdown_loader_keeps_syntax_and_reads_title(fixtures_dir: Path) -> None:
    document = load_document(fixtures_dir / "guide.md")

    assert document.media_type == "text/markdown"
    assert document.metadata == {"title": "Install"}
    assert document.text.startswith("# Install\n\n## Linux")
    assert "```bash\n# this comment is not a heading" in document.text


def test_markdown_title_requires_leading_h1(tmp_path: Path) -> None:
    path = tmp_path / "no-title.md"
    path.write_text("Intro paragraph.\n\n# Later heading\n", encoding="utf-8")
    assert load_document(path).metadata == {}


def test_html_loader_extracts_visible_text(fixtures_dir: Path) -> None:
    document = load_document(fixtures_dir / "page.html")

    assert document.media_type == "text/html"
    assert document.metadata == {"title": "Retrieval & Ranking"}
    assert document.text == (
        "Retrieval\n\n"
        "Hybrid search mixes keyword and vector scores.\n\n"
        "BM25\n\n"
        "Dense vectors\n\n"
        "First line\nSecond line\n\n"
        "def f():\n    return 1\n\n"
        "Caf\N{LATIN SMALL LETTER E WITH ACUTE} <tags> are decoded."
    )


def test_html_loader_drops_script_style_and_title_from_body(fixtures_dir: Path) -> None:
    text = load_document(fixtures_dir / "page.html").text
    for hidden in ("do not index", "also hidden", "color: red", "Ranking"):
        assert hidden not in text


def test_html_loader_handles_fragments_without_title(tmp_path: Path) -> None:
    path = tmp_path / "fragment.htm"
    path.write_text("<div>one<div>two</div></div>three<br/>four", encoding="utf-8")
    document = load_document(path)
    assert document.metadata == {}
    assert document.text == "one\n\ntwo\n\nthree\nfour"
    assert HtmlLoader().load(path).metadata == {}


def test_html_loader_handles_omitted_head_end_tag(tmp_path: Path) -> None:
    path = tmp_path / "implicit.html"
    path.write_text(
        "<html><head><title>T</title><meta charset=utf-8><body><p>Body text</p>",
        encoding="utf-8",
    )
    document = load_document(path)
    assert document.metadata == {"title": "T"}
    assert document.text == "Body text"


def test_pdf_fixture_matches_builder() -> None:
    assert SAMPLE_PDF_PATH.read_bytes() == build_sample_pdf()


def test_pdf_loader_extracts_text_and_page_count() -> None:
    document = load_document(SAMPLE_PDF_PATH)

    assert document.media_type == "application/pdf"
    assert document.metadata == {"page_count": 2, "title": SAMPLE_PDF_TITLE}
    assert document.text == (
        "Retrieval augmented generation\nPage one explains ingestion.\n\n"
        "Page two covers chunking and offsets."
    )


def test_pdf_loader_counts_pages_without_title(tmp_path: Path) -> None:
    path = tmp_path / "three.pdf"
    path.write_bytes(build_text_pdf(["one", "two", "three"]))
    document = load_document(path)
    assert document.metadata == {"page_count": 3}
    assert document.text == "one\n\ntwo\n\nthree"


def test_pdf_without_text_is_empty_document(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    path.write_bytes(build_text_pdf([""]))
    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_corrupt_pdf_raises_load_error(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(DocumentLoadError, match="cannot parse PDF") as error:
        load_document(path)
    assert error.value.path == path


def test_invalid_utf8_raises_load_error(tmp_path: Path) -> None:
    path = tmp_path / "latin1.txt"
    path.write_bytes("caf\N{LATIN SMALL LETTER E WITH ACUTE}".encode("latin-1"))
    with pytest.raises(DocumentLoadError, match="not valid UTF-8"):
        load_document(path)


def test_empty_file_raises_empty_document_error(tmp_path: Path) -> None:
    path = tmp_path / "empty.md"
    path.write_text("  \n\n\t\n", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_directory_is_not_a_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="not a file"):
        load_document(tmp_path)


def test_unsupported_extension_raises_typed_error(tmp_path: Path) -> None:
    path = tmp_path / "report.docx"
    path.write_bytes(b"PK")
    with pytest.raises(UnsupportedFormatError, match=r"'\.docx'") as error:
        load_document(path)
    assert error.value.extension == ".docx"
    assert ".pdf" in str(error.value)


def test_file_without_extension_is_unsupported(tmp_path: Path) -> None:
    path = tmp_path / "README"
    path.write_text("text", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError, match="no extension"):
        load_document(path)


def test_registry_lookup_is_case_insensitive(tmp_path: Path) -> None:
    path = tmp_path / "UPPER.TXT"
    path.write_text("shout", encoding="utf-8")
    assert load_document(path).text == "shout"


def test_default_registry_extensions() -> None:
    assert default_registry().extensions == [".htm", ".html", ".markdown", ".md", ".pdf", ".txt"]


def test_registry_rejects_duplicate_registration_unless_replacing() -> None:
    registry = LoaderRegistry()
    registry.register("txt", TextLoader())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(".TXT", TextLoader())
    registry.register(".txt", TextLoader(), replace=True)
    assert registry.extensions == [".txt"]


def test_registry_accepts_custom_loaders(tmp_path: Path) -> None:
    class CsvLoader:
        media_type = "text/csv"

        def load(self, path: Path) -> ExtractedText:
            return ExtractedText(path.read_text(encoding="utf-8"), {"rows": 2})

    registry = LoaderRegistry()
    registry.register(".csv", CsvLoader())
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")

    document = load_document(path, registry)

    assert document.media_type == "text/csv"
    assert document.metadata == {"rows": 2}


def test_pdf_pages_are_mapped_to_text_offsets(tmp_path: Path) -> None:
    path = tmp_path / "manual.pdf"
    path.write_bytes(build_text_pdf(["Alpha on one.", "", "Gamma on three."]))

    document = load_document(path)

    gamma = document.text.index("Gamma")
    assert document.page_starts == (0, gamma, gamma)
    assert document.pages_of(0, 5) == PageRange(first=1, last=1)
    assert document.pages_of(gamma, gamma + 5) == PageRange(first=3, last=3)
    assert document.pages_of(0, len(document.text)) == PageRange(first=1, last=3)


def test_formats_without_pages_have_no_page_starts(fixtures_dir: Path) -> None:
    for name in ("guide.md", "page.html", "plain.txt"):
        document = load_document(fixtures_dir / name)
        assert document.page_starts == ()
        assert document.pages_of(0, 1) is None
