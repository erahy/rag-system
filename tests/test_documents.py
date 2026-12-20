"""Filters on document fields, resolved to document ids."""

from pathlib import Path

import pytest

from rag_system.documents import document_title, resolve_filter
from rag_system.models import Document
from rag_system.storage.base import MetadataFilter


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "corpus"


@pytest.fixture
def documents(root: Path) -> dict[str, Document]:
    def document(name: str, media_type: str, title: str | None) -> Document:
        return Document.create(
            source=(root.resolve() / name).as_posix(),
            media_type=media_type,
            text=name,
            metadata={} if title is None else {"title": title},
        )

    return {
        name: document(name, media_type, title)
        for name, media_type, title in (
            ("guide.md", "text/markdown", "Guide"),
            ("old/guide.md", "text/markdown", "Guide"),
            ("guide.html", "text/html", "Guide"),
            ("notes.txt", "text/plain", None),
            ("blank.html", "text/html", "  "),
        )
    }


def names(where: MetadataFilter | None, documents: dict[str, Document]) -> set[str]:
    assert where is not None
    ids = where["document_id"]
    assert isinstance(ids, frozenset)
    return {name for name, document in documents.items() if document.id in ids}


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        ({"source": "guide.md"}, {"guide.md"}),
        ({"source": "old/guide.md"}, {"old/guide.md"}),
        ({"media_type": "text/html"}, {"guide.html", "blank.html"}),
        ({"title": "Guide"}, {"guide.md", "old/guide.md", "guide.html"}),
        ({"title": "Guide", "media_type": "text/html"}, {"guide.html"}),
        ({"title": None}, {"notes.txt", "blank.html"}),
        ({"title": "guide"}, set()),
        ({"source": "elsewhere.md"}, set()),
    ],
)
def test_document_fields_become_document_ids(
    documents: dict[str, Document], root: Path, where: MetadataFilter, expected: set[str]
) -> None:
    by_id = {document.id: document for document in documents.values()}
    resolved = resolve_filter(where, by_id, source_root=root)
    assert resolved is not None
    assert resolved.keys() == {"document_id"}
    assert names(resolved, documents) == expected


def test_chunk_conditions_are_kept(documents: dict[str, Document], root: Path) -> None:
    where = {"heading_path": "Setup", "title": "Guide"}
    resolved = resolve_filter(where, documents, source_root=root)
    assert resolved is not None
    assert resolved["heading_path"] == "Setup"
    assert resolved.keys() == {"heading_path", "document_id"}
    assert where == {"heading_path": "Setup", "title": "Guide"}


def test_a_given_document_id_must_hold_as_well(documents: dict[str, Document]) -> None:
    guide, notes = documents["guide.md"].id, documents["notes.txt"].id
    both = frozenset({guide, notes})
    for given, expected in ((guide, {"guide.md"}), (notes, set()), (both, {"guide.md"})):
        where: MetadataFilter = {"title": "Guide", "document_id": given}
        assert names(resolve_filter(where, documents), documents) == expected


@pytest.mark.parametrize("where", [None, {}, {"heading_path": "Setup"}, {"document_id": "x"}])
def test_filters_without_document_fields_are_unchanged(
    documents: dict[str, Document], where: MetadataFilter | None
) -> None:
    assert resolve_filter(where, documents) is where


def test_the_absolute_source_does_not_match_when_there_is_a_root(
    documents: dict[str, Document], root: Path
) -> None:
    source = documents["guide.md"].source
    assert names(resolve_filter({"source": source}, documents, source_root=root), documents) == (
        set()
    )
    assert names(resolve_filter({"source": source}, documents), documents) == {"guide.md"}


def test_blank_titles_count_as_missing(documents: dict[str, Document]) -> None:
    assert document_title(documents["guide.md"]) == "Guide"
    assert document_title(documents["blank.html"]) is None
