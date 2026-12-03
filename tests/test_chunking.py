import itertools
import random
from collections.abc import Callable
from pathlib import Path

import pytest

from rag_system.chunking import (
    HEADING_PATH_KEY,
    Chunker,
    FixedSizeChunker,
    MarkdownChunker,
    RecursiveChunker,
    build_chunker,
)
from rag_system.config import ChunkingSettings, ChunkingStrategy
from rag_system.ingestion import load_document, normalize_text
from rag_system.models import Chunk, Document

ChunkerFactory = Callable[[int, int], Chunker]

CHUNKERS: dict[str, ChunkerFactory] = {
    "fixed": FixedSizeChunker,
    "recursive": RecursiveChunker,
    "markdown": MarkdownChunker,
}

PROSE = (
    "Retrieval systems split documents into chunks. Each chunk is embedded and stored.\n\n"
    "At query time the closest chunks are returned! Are they always relevant? Not always.\n"
    "Rerankers reorder candidates.\n\n"
    "Evaluation measures recall, precision and ranking quality across a labelled set of "
    "questions. Citations point back to exact character offsets in the source text."
)


def make_document(text: str, source: str = "/docs/test.md") -> Document:
    return Document.create(source=source, media_type="text/markdown", text=text)


def assert_valid_chunks(document: Document, chunks: list[Chunk], chunk_size: int) -> None:
    for index, chunk in enumerate(chunks):
        assert document.text[chunk.start : chunk.end] == chunk.text
        assert 0 < len(chunk.text) <= chunk_size
        assert chunk.text == chunk.text.strip()
        assert chunk.index == index
        assert chunk.document_id == document.id
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    for previous, current in itertools.pairwise(chunks):
        assert previous.start < current.start
        assert previous.end < current.end


def assert_covers_all_content(document: Document, chunks: list[Chunk]) -> None:
    covered = [False] * len(document.text)
    for chunk in chunks:
        covered[chunk.start : chunk.end] = [True] * (chunk.end - chunk.start)
    missing = [i for i, char in enumerate(document.text) if not char.isspace() and not covered[i]]
    assert missing == []


@pytest.fixture(params=sorted(CHUNKERS))
def chunker_factory(request: pytest.FixtureRequest) -> ChunkerFactory:
    return CHUNKERS[request.param]


@pytest.mark.parametrize(("size", "overlap"), [(40, 0), (40, 10), (80, 30), (120, 0), (17, 16)])
def test_offsets_sizes_and_coverage(
    chunker_factory: ChunkerFactory, size: int, overlap: int
) -> None:
    document = make_document(PROSE)
    chunks = chunker_factory(size, overlap).chunk(document)

    assert len(chunks) > 1
    assert_valid_chunks(document, chunks, size)
    assert_covers_all_content(document, chunks)


def random_markdown(rng: random.Random) -> str:
    blocks: list[str] = []
    for _ in range(rng.randint(1, 12)):
        kind = rng.random()
        if kind < 0.25:
            blocks.append("#" * rng.randint(1, 4) + " Heading " + str(rng.randint(0, 99)))
        elif kind < 0.35:
            blocks.append("```\n# not a heading\ncode line\n```")
        else:
            words = [
                "x" * rng.randint(1, 40) if rng.random() < 0.05 else rng.choice(["alpha", "be."])
                for _ in range(rng.randint(1, 60))
            ]
            separators = [rng.choice([" ", " ", " ", "\n", "  "]) for _ in words]
            blocks.append("".join(w + s for w, s in zip(words, separators, strict=True)).strip())
    return normalize_text("\n\n".join(blocks))


@pytest.mark.parametrize("seed", range(40))
def test_random_documents_keep_invariants(chunker_factory: ChunkerFactory, seed: int) -> None:
    rng = random.Random(seed)
    document = make_document(random_markdown(rng))
    size = rng.randint(1, 120)
    overlap = rng.randint(0, size - 1)

    chunks = chunker_factory(size, overlap).chunk(document)

    assert_valid_chunks(document, chunks, size)
    assert_covers_all_content(document, chunks)


def test_empty_document_has_no_chunks(chunker_factory: ChunkerFactory) -> None:
    assert chunker_factory(50, 10).chunk(make_document("")) == []


def test_whitespace_document_has_no_chunks(chunker_factory: ChunkerFactory) -> None:
    assert chunker_factory(5, 1).chunk(make_document(" \n\n \t ")) == []


def test_text_shorter_than_chunk_size_is_one_chunk(chunker_factory: ChunkerFactory) -> None:
    document = make_document("A short note.")
    chunks = chunker_factory(100, 20).chunk(document)

    assert [(c.start, c.end, c.text) for c in chunks] == [(0, 13, "A short note.")]


@pytest.mark.parametrize("overlap", [0, 4])
def test_single_huge_word_is_split_within_size(
    chunker_factory: ChunkerFactory, overlap: int
) -> None:
    word = "x" * 95
    document = make_document(f"tiny {word} end")
    chunks = chunker_factory(20, overlap).chunk(document)

    assert_valid_chunks(document, chunks, 20)
    assert_covers_all_content(document, chunks)


def test_chunking_is_deterministic(chunker_factory: ChunkerFactory) -> None:
    document = make_document(PROSE)
    chunker = chunker_factory(60, 15)
    assert chunker.chunk(document) == chunker.chunk(document)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (10, 10), (10, 11), (10, -1)])
def test_invalid_window_is_rejected(
    chunker_factory: ChunkerFactory, size: int, overlap: int
) -> None:
    with pytest.raises(ValueError, match="chunk_"):
        chunker_factory(size, overlap)


def test_fixed_windows_step_by_size_minus_overlap() -> None:
    document = make_document("abcdefghijklmnopqrstuvwxyz")
    chunks = FixedSizeChunker(10, 3).chunk(document)

    assert [(c.start, c.end) for c in chunks] == [(0, 10), (7, 17), (14, 24), (21, 26)]
    for previous, current in itertools.pairwise(chunks):
        assert previous.text[-3:] == current.text[:3]


def test_fixed_without_overlap_partitions_text() -> None:
    document = make_document("abcdefghijklmnopqrstuvwxyz")
    chunks = FixedSizeChunker(8).chunk(document)
    assert "".join(c.text for c in chunks) == document.text


def test_fixed_trims_whitespace_at_window_edges() -> None:
    document = make_document("abcd    efgh")
    chunks = FixedSizeChunker(6).chunk(document)
    assert [(c.start, c.end, c.text) for c in chunks] == [(0, 4, "abcd"), (8, 12, "efgh")]


def test_fixed_does_not_emit_duplicate_or_contained_chunks_after_trimming() -> None:
    document = make_document("ab      cd      ef")
    chunks = FixedSizeChunker(5, 4).chunk(document)

    assert [c.text for c in chunks] == ["ab", "cd", "ef"]
    assert_valid_chunks(document, chunks, 5)


def test_recursive_keeps_paragraphs_whole_when_they_fit() -> None:
    first = "First paragraph has a few words."
    second = "Second paragraph is also short."
    document = make_document(f"{first}\n\n{second}")

    chunks = RecursiveChunker(40).chunk(document)

    assert [c.text for c in chunks] == [first, second]


def test_recursive_prefers_sentence_boundaries_over_words() -> None:
    document = make_document("One short sentence. Another short sentence. A third one here.")
    chunks = RecursiveChunker(45).chunk(document)
    assert [c.text for c in chunks] == [
        "One short sentence. Another short sentence.",
        "A third one here.",
    ]


def test_recursive_never_cuts_words_that_fit() -> None:
    document = make_document(PROSE)
    for chunk in RecursiveChunker(30, 10).chunk(document):
        assert chunk.start == 0 or document.text[chunk.start - 1].isspace()
        assert chunk.end == len(document.text) or document.text[chunk.end].isspace()


def test_recursive_overlap_is_bounded_and_present() -> None:
    document = make_document(" ".join(f"word{i:02d}" for i in range(40)))
    chunks = RecursiveChunker(50, 15).chunk(document)

    for previous, current in itertools.pairwise(chunks):
        shared = previous.end - current.start
        assert 0 < shared <= 15
        assert document.text[current.start : previous.end] in previous.text


def test_recursive_without_overlap_does_not_overlap() -> None:
    document = make_document(PROSE)
    chunks = RecursiveChunker(50).chunk(document)
    for previous, current in itertools.pairwise(chunks):
        assert previous.end <= current.start


def test_markdown_attaches_heading_paths(fixtures_dir: Path) -> None:
    document = load_document(fixtures_dir / "guide.md")
    chunks = MarkdownChunker(1000).chunk(document)

    assert [c.metadata[HEADING_PATH_KEY] for c in chunks] == [
        "Install > Linux",
        "Install > macOS",
        "Usage",
    ]
    assert chunks[0].text.startswith("# Install\n\n## Linux")
    assert "# this comment is not a heading" in chunks[0].text
    assert_valid_chunks(document, chunks, 1000)


def test_markdown_preamble_has_empty_heading_path() -> None:
    document = make_document("Intro text.\n\n# Title\n\nBody.")
    chunks = MarkdownChunker(100).chunk(document)
    assert [(c.text, c.metadata[HEADING_PATH_KEY]) for c in chunks] == [
        ("Intro text.", ""),
        ("# Title\n\nBody.", "Title"),
    ]


def test_markdown_heading_levels_reset_the_path() -> None:
    text = "# A\n\na\n\n## B\n\nb\n\n### C\n\nc\n\n## D ##\n\nd\n\n# E\n\ne"
    chunks = MarkdownChunker(100).chunk(make_document(text))
    assert [c.metadata[HEADING_PATH_KEY] for c in chunks] == [
        "A",
        "A > B",
        "A > B > C",
        "A > D",
        "E",
    ]


def test_markdown_does_not_fold_empty_heading_into_sibling() -> None:
    chunks = MarkdownChunker(100).chunk(make_document("# A\n\n# B\n\ntext"))
    assert [(c.text, c.metadata[HEADING_PATH_KEY]) for c in chunks] == [
        ("# A", "A"),
        ("# B\n\ntext", "B"),
    ]


def test_markdown_ignores_headings_in_fences() -> None:
    text = "# Real\n\n~~~\n# fake\n~~~\n\n````\n```\n## also fake\n````\n\nafter"
    chunks = MarkdownChunker(500).chunk(make_document(text))
    assert len(chunks) == 1
    assert chunks[0].metadata[HEADING_PATH_KEY] == "Real"


def test_markdown_splits_long_sections_recursively_without_crossing_sections() -> None:
    body = " ".join(f"token{i}" for i in range(60))
    text = f"# Long\n\n{body}\n\n# Short\n\nend"
    document = make_document(text)
    chunks = MarkdownChunker(80, 20).chunk(document)

    long_chunks = [c for c in chunks if c.metadata[HEADING_PATH_KEY] == "Long"]
    assert len(long_chunks) > 1
    assert chunks[-1].text == "# Short\n\nend"
    assert all(c.end <= text.index("# Short") for c in long_chunks)
    assert_valid_chunks(document, chunks, 80)
    assert_covers_all_content(document, chunks)


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (ChunkingStrategy.FIXED, FixedSizeChunker),
        (ChunkingStrategy.RECURSIVE, RecursiveChunker),
        (ChunkingStrategy.MARKDOWN, MarkdownChunker),
    ],
)
def test_factory_builds_configured_strategy(strategy: ChunkingStrategy, expected: type) -> None:
    chunker = build_chunker(ChunkingSettings(strategy=strategy, chunk_size=300, chunk_overlap=30))
    assert type(chunker) is expected
    assert isinstance(chunker, FixedSizeChunker | RecursiveChunker | MarkdownChunker)
    assert chunker.chunk_size == 300
    assert chunker.chunk_overlap == 30
