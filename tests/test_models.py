import pytest
from pydantic import ValidationError

from rag_system.models import Chunk, Document, PageRange


def make_document(text: str = "alpha beta gamma", source: str = "/docs/a.txt") -> Document:
    return Document.create(source=source, media_type="text/plain", text=text)


def test_document_id_is_deterministic() -> None:
    assert make_document().id == make_document().id
    assert len(make_document().id) == 32


def test_document_id_depends_on_source_and_content() -> None:
    base = make_document()
    assert make_document(source="/docs/b.txt").id != base.id
    assert make_document(text="alpha beta delta").id != base.id


def test_document_rejects_inconsistent_ids() -> None:
    document = make_document()
    data = document.model_dump()
    data["text"] = "tampered"
    with pytest.raises(ValidationError, match="content_hash"):
        Document.model_validate(data)
    data = document.model_dump()
    data["id"] = "0" * 32
    with pytest.raises(ValidationError, match="id does not match"):
        Document.model_validate(data)


def test_document_round_trips_through_json() -> None:
    document = Document.create(
        source="/docs/a.md", media_type="text/markdown", text="# T", metadata={"title": "T"}
    )
    assert Document.model_validate_json(document.model_dump_json()) == document


def test_chunk_from_span_slices_document_text() -> None:
    document = make_document()
    chunk = Chunk.from_span(document, index=0, start=6, end=10, metadata={"k": "v"})
    assert chunk.text == "beta"
    assert document.text[chunk.start : chunk.end] == chunk.text
    assert chunk.document_id == document.id
    assert chunk.metadata == {"k": "v"}


def test_chunk_id_is_deterministic_per_span() -> None:
    document = make_document()
    first = Chunk.from_span(document, index=0, start=0, end=5)
    assert first.id == Chunk.from_span(document, index=3, start=0, end=5).id
    assert first.id != Chunk.from_span(document, index=0, start=6, end=10).id


@pytest.mark.parametrize(("start", "end"), [(-1, 3), (3, 3), (5, 2), (0, 999)])
def test_chunk_rejects_invalid_spans(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="invalid span"):
        Chunk.from_span(make_document(), index=0, start=start, end=end)


def test_chunk_rejects_whitespace_only_text() -> None:
    with pytest.raises(ValidationError, match="whitespace"):
        Chunk.from_span(make_document(), index=0, start=5, end=6)


def test_chunk_rejects_text_that_does_not_match_offsets() -> None:
    chunk = Chunk.from_span(make_document(), index=0, start=0, end=5)
    data = chunk.model_dump()
    data["end"] = 7
    with pytest.raises(ValidationError, match="end - start"):
        Chunk.model_validate(data)


def paged_document(*starts: int) -> Document:
    return Document.create(
        source="/d.pdf", media_type="application/pdf", text="one\n\ntwo", page_starts=starts
    )


@pytest.mark.parametrize(
    ("start", "end", "first", "last"), [(0, 3, 1, 1), (5, 8, 2, 2), (0, 5, 1, 1), (2, 6, 1, 2)]
)
def test_pages_of_a_span(start: int, end: int, first: int, last: int) -> None:
    assert paged_document(0, 5).pages_of(start, end) == PageRange(first=first, last=last)


@pytest.mark.parametrize(("start", "end"), [(-1, 3), (3, 3), (0, 9)])
def test_pages_of_rejects_invalid_spans(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="invalid span"):
        paged_document(0, 5).pages_of(start, end)


@pytest.mark.parametrize("starts", [(1, 5), (0, 5, 4), (0, 9)])
def test_document_rejects_page_starts_that_do_not_fit_the_text(starts: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError, match="page_starts"):
        paged_document(*starts)


def test_page_starts_do_not_change_the_document_id() -> None:
    assert paged_document(0, 5).id == paged_document().id


def test_page_range_text_and_order() -> None:
    assert str(PageRange(first=3, last=3)) == "page 3"
    assert str(PageRange(first=3, last=5)) == "pages 3-5"
    with pytest.raises(ValidationError, match="last must not be before first"):
        PageRange(first=3, last=2)
