from pathlib import Path

import pytest

from rag_system.ingestion import ingest_directory, ingest_path
from tests.pdf_builder import build_text_pdf


@pytest.fixture
def mixed_dir(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    (root / "nested").mkdir(parents=True)
    (root / "good.txt").write_text("A good text file.", encoding="utf-8")
    (root / "nested" / "good.md").write_text("# Heading\n\nBody.", encoding="utf-8")
    (root / "nested" / "good.pdf").write_bytes(build_text_pdf(["PDF page text."]))
    (root / "broken.pdf").write_bytes(b"%PDF-1.4 truncated garbage")
    (root / "latin1.txt").write_bytes(b"caf\xe9")
    (root / "empty.html").write_text("<script>only()</script>", encoding="utf-8")
    (root / "notes.docx").write_bytes(b"PK\x03\x04")
    return root


def test_fixture_directory_ingests_cleanly(fixtures_dir: Path) -> None:
    result = ingest_directory(fixtures_dir)

    assert result.failures == []
    assert sorted(Path(d.source).name for d in result.documents) == [
        "guide.md",
        "page.html",
        "plain.txt",
        "sample.pdf",
    ]


def test_directory_ingest_collects_failures_without_aborting(mixed_dir: Path) -> None:
    result = ingest_directory(mixed_dir)

    loaded = sorted(Path(d.source).name for d in result.documents)
    assert loaded == ["good.md", "good.pdf", "good.txt"]

    failures = {failure.path.name: failure for failure in result.failures}
    assert {name: f.error_type for name, f in failures.items()} == {
        "broken.pdf": "DocumentLoadError",
        "empty.html": "EmptyDocumentError",
        "latin1.txt": "DocumentLoadError",
        "notes.docx": "UnsupportedFormatError",
    }
    assert "unsupported file type '.docx'" in failures["notes.docx"].message


def test_directory_ingest_can_skip_subdirectories(mixed_dir: Path) -> None:
    result = ingest_directory(mixed_dir, recursive=False)
    assert [Path(d.source).name for d in result.documents] == ["good.txt"]


def test_directory_ingest_skips_hidden_files_and_directories(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD.txt").write_text("ref", encoding="utf-8")
    (tmp_path / ".hidden.md").write_text("# secret", encoding="utf-8")
    (tmp_path / "visible.md").write_text("# shown", encoding="utf-8")

    result = ingest_directory(tmp_path)

    assert [Path(d.source).name for d in result.documents] == ["visible.md"]
    assert result.failures == []


def test_directory_ingest_is_deterministic(mixed_dir: Path) -> None:
    first, second = ingest_directory(mixed_dir), ingest_directory(mixed_dir)
    assert [d.id for d in first.documents] == [d.id for d in second.documents]
    assert first.failures == second.failures


def test_ingest_directory_requires_directory(tmp_path: Path) -> None:
    file_path = tmp_path / "a.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        ingest_directory(file_path)


def test_ingest_path_reports_single_file_failure(mixed_dir: Path) -> None:
    result = ingest_path(mixed_dir / "notes.docx")
    assert result.documents == []
    assert [f.error_type for f in result.failures] == ["UnsupportedFormatError"]


def test_ingest_path_loads_single_file(mixed_dir: Path) -> None:
    result = ingest_path(mixed_dir / "good.txt")
    assert [d.text for d in result.documents] == ["A good text file."]
    assert result.failures == []
