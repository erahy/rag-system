"""Context assembly and citation parsing (no model involved)."""

from pathlib import Path

import pytest

from rag_system.documents import source_label
from rag_system.generation import (
    INSUFFICIENT_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
    assemble_context,
    build_messages,
    find_markers,
    is_insufficient_context_answer,
    parse_citations,
)
from rag_system.generation.context import PASSAGE_SEPARATOR, render_passage
from rag_system.models import Chunk, Document, PageRange
from rag_system.storage.base import SearchHit

ALPHA = "Alpha jobs are stored in SQLite. Alpha workers poll every second."
BETA = "Beta retries use exponential backoff. Beta gives up after five attempts."


@pytest.fixture
def documents(tmp_path: Path) -> dict[str, Document]:
    alpha = Document.create(
        source=(tmp_path / "corpus" / "alpha.md").as_posix(),
        media_type="text/markdown",
        text=ALPHA,
        metadata={"title": "Alpha guide"},
    )
    beta = Document.create(
        source=(tmp_path / "corpus" / "sub" / "beta.txt").as_posix(),
        media_type="text/plain",
        text=BETA,
    )
    return {alpha.id: alpha, beta.id: beta}


def span(document: Document, needle: str) -> Chunk:
    start = document.text.index(needle)
    return Chunk.from_span(document, index=0, start=start, end=start + len(needle))


@pytest.fixture
def hits(documents: dict[str, Document]) -> list[SearchHit]:
    alpha, beta = documents.values()
    return [
        SearchHit(span(beta, "Beta retries use exponential backoff."), 3.0),
        SearchHit(span(alpha, "Alpha jobs are stored in SQLite."), 2.0),
        SearchHit(span(alpha, "Alpha workers poll every second."), 1.0),
    ]


def test_passages_are_numbered_by_rank_with_source_and_title(
    hits: list[SearchHit], documents: dict[str, Document], tmp_path: Path
) -> None:
    context = assemble_context(hits, documents, 10_000, source_root=tmp_path / "corpus")

    assert [p.rank for p in context.passages] == [1, 2, 3]
    assert context.dropped == []
    assert context.text.split(PASSAGE_SEPARATOR) == [
        "[1] source: sub/beta.txt\nBeta retries use exponential backoff.",
        "[2] source: alpha.md | title: Alpha guide\nAlpha jobs are stored in SQLite.",
        "[3] source: alpha.md | title: Alpha guide\nAlpha workers poll every second.",
    ]
    assert context.passages[0].source == (tmp_path / "corpus" / "sub" / "beta.txt").as_posix()
    assert context.passages[0].score == 3.0


def test_budget_keeps_the_best_ranked_prefix_and_records_the_rest(
    hits: list[SearchHit], documents: dict[str, Document]
) -> None:
    first_two = (
        len(render_passage(assemble_context(hits[:1], documents, 10_000).passages[0]))
        + len(PASSAGE_SEPARATOR)
        + len(render_passage(assemble_context(hits, documents, 10_000).passages[1]))
    )

    exact = assemble_context(hits, documents, first_two)
    one_short = assemble_context(hits, documents, first_two - 1)

    assert [p.rank for p in exact.passages] == [1, 2]
    assert [p.rank for p in exact.dropped] == [3]
    assert len(exact.text) == first_two
    assert [p.rank for p in one_short.passages] == [1]
    assert [p.rank for p in one_short.dropped] == [2, 3]


def test_a_lower_ranked_passage_never_jumps_a_dropped_one(
    documents: dict[str, Document],
) -> None:
    alpha, beta = documents.values()
    long_hit = SearchHit(span(beta, BETA), 2.0)
    short_hit = SearchHit(span(alpha, "Alpha jobs are stored in SQLite."), 1.0)
    budget = len(render_passage(assemble_context([short_hit], documents, 10_000).passages[0]))

    context = assemble_context([long_hit, short_hit], documents, budget)

    assert context.passages == []
    assert [p.rank for p in context.dropped] == [1, 2]
    assert context.text == ""


def test_no_hits_give_an_empty_context(documents: dict[str, Document]) -> None:
    context = assemble_context([], documents, 100)
    assert (context.passages, context.dropped, context.text) == ([], [], "")


def test_budget_must_be_positive(hits: list[SearchHit], documents: dict[str, Document]) -> None:
    with pytest.raises(ValueError, match="char_budget"):
        assemble_context(hits, documents, 0)


def test_unknown_document_is_an_error(hits: list[SearchHit]) -> None:
    with pytest.raises(ValueError, match="not in the documents mapping"):
        assemble_context(hits, {}, 1000)


def test_source_outside_root_keeps_its_full_path(tmp_path: Path) -> None:
    source = (tmp_path / "elsewhere" / "x.md").as_posix()
    assert source_label(source, tmp_path / "corpus") == source
    assert source_label(source, None) == source


def test_messages_carry_rules_context_and_question(
    hits: list[SearchHit], documents: dict[str, Document]
) -> None:
    context = assemble_context(hits, documents, 10_000)
    system, user = build_messages("  How do retries back off?  ", context)

    assert system.role == "system"
    assert system.content == SYSTEM_PROMPT
    assert "only" in SYSTEM_PROMPT
    assert "[1]" in SYSTEM_PROMPT
    assert INSUFFICIENT_CONTEXT_ANSWER in SYSTEM_PROMPT
    assert user.role == "user"
    assert context.text in user.content
    assert user.content.endswith("Question: How do retries back off?")


@pytest.mark.parametrize(
    ("text", "markers"),
    [
        ("Backoff is exponential [1].", [1]),
        ("Stored in SQLite [2][3], polled [2].", [2, 3, 2]),
        ("Both [1, 3] and [ 2 ].", [1, 3, 2]),
        ("No markers here.", []),
        ("Not markers: [a], [], [1a], list[int].", []),
    ],
)
def test_find_markers(text: str, markers: list[int]) -> None:
    assert find_markers(text) == markers


def test_citations_map_to_exact_document_spans(
    hits: list[SearchHit], documents: dict[str, Document]
) -> None:
    context = assemble_context(hits, documents, 10_000)

    parsed = parse_citations("SQLite [2]. Backoff [1]. Again [2][1].", context.passages)

    assert [c.number for c in parsed.citations] == [2, 1]
    assert parsed.invalid_markers == []
    for citation in parsed.citations:
        passage = context.passages[citation.number - 1]
        document = documents[citation.document_id]
        assert citation.chunk_id == passage.chunk.id
        assert citation.source == document.source
        assert document.text[citation.start : citation.end] == passage.chunk.text


def test_out_of_range_markers_are_reported_not_dropped(
    hits: list[SearchHit], documents: dict[str, Document]
) -> None:
    context = assemble_context(hits, documents, 10_000)

    parsed = parse_citations("A [0]. B [4]. C [1]. D [4][9].", context.passages)

    assert [c.number for c in parsed.citations] == [1]
    assert parsed.invalid_markers == [0, 4, 9]


def test_marker_of_a_dropped_passage_is_invalid(
    hits: list[SearchHit], documents: dict[str, Document]
) -> None:
    context = assemble_context(hits[:1], documents, 10_000)
    parsed = parse_citations("Polls every second [2].", context.passages)
    assert parsed.citations == []
    assert parsed.invalid_markers == [2]


def test_no_markers_give_no_citations(
    hits: list[SearchHit], documents: dict[str, Document]
) -> None:
    context = assemble_context(hits, documents, 10_000)
    parsed = parse_citations("An answer without any citation.", context.passages)
    assert (parsed.citations, parsed.invalid_markers) == ([], [])


@pytest.mark.parametrize(
    ("text", "declined"),
    [
        (INSUFFICIENT_CONTEXT_ANSWER, True),
        ("i don't know based on the provided context", True),
        ("I don\N{RIGHT SINGLE QUOTATION MARK}t know based on the provided context.", True),
        ("  I don't know based on the provided context. The passages cover only retries.", True),
        ("Retries back off exponentially [1].", False),
        ("I don't know.", False),
    ],
)
def test_insufficient_context_answer_detection(text: str, declined: bool) -> None:
    assert is_insufficient_context_answer(text) is declined


def test_pages_reach_the_prompt_header_and_the_citation() -> None:
    document = Document.create(
        source="/corpus/manual.pdf",
        media_type="application/pdf",
        text="First page.\n\nSecond page.",
        page_starts=(0, 13),
    )
    hits = [
        SearchHit(span(document, "Second page."), 2.0),
        SearchHit(span(document, document.text), 1.0),
    ]

    context = assemble_context(hits, {document.id: document}, 1000)

    assert context.text.startswith("[1] source: /corpus/manual.pdf | page 2\nSecond page.")
    assert "[2] source: /corpus/manual.pdf | pages 1-2\n" in context.text
    [citation] = parse_citations("Yes [1].", context.passages).citations
    assert citation.pages == PageRange(first=2, last=2)


def test_formats_without_pages_have_no_page_in_header_or_citation(
    hits: list[SearchHit], documents: dict[str, Document]
) -> None:
    context = assemble_context(hits, documents, 10_000)
    header = render_passage(context.passages[0]).splitlines()[0]
    assert header == f"[1] source: {context.passages[0].label}"
    [citation] = parse_citations("Yes [1].", context.passages).citations
    assert citation.pages is None
