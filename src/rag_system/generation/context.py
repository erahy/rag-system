"""Context assembly: retrieved hits become numbered passages within a character budget."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from rag_system.models import Chunk, Document, PageRange
from rag_system.storage.base import SearchHit

PASSAGE_SEPARATOR = "\n\n"


class ContextPassage(BaseModel):
    """One retrieved chunk with the document fields the prompt and citations need.

    ``rank`` is the 1-based position in the retriever's results. Passages that were sent to the
    model are numbered by rank, so a used passage's citation marker is ``[rank]``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int = Field(ge=1)
    chunk: Chunk
    score: float
    source: str = Field(description="The document's canonical source (absolute POSIX path).")
    label: str = Field(description="How the source is shown to the model and the reader.")
    title: str | None = None
    pages: PageRange | None = Field(
        default=None, description="Pages the chunk is on; None for formats without pages."
    )


class AssembledContext(BaseModel):
    """The passages sent to the model (``[1]`` to ``[n]``), the ones dropped, and the text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passages: list[ContextPassage]
    dropped: list[ContextPassage]
    text: str
    char_budget: int


def render_passage(passage: ContextPassage) -> str:
    header = f"[{passage.rank}] source: {passage.label}"
    if passage.title:
        header += f" | title: {passage.title}"
    if passage.pages:
        header += f" | {passage.pages}"
    return f"{header}\n{passage.chunk.text}"


def source_label(source: str, root: Path | None) -> str:
    """``source`` relative to ``root`` when it lies under it, else ``source`` unchanged.

    Relative labels keep the prompt short and keep local absolute paths out of requests to a
    hosted model.
    """
    if root is None:
        return source
    try:
        return Path(source).relative_to(root.resolve()).as_posix()
    except ValueError:
        return source


def build_passages(
    hits: Sequence[SearchHit],
    documents: Mapping[str, Document],
    *,
    source_root: Path | None = None,
) -> list[ContextPassage]:
    """Number ``hits`` in rank order and join each with its document's source and title.

    Raises:
        ValueError: a hit's document is not in ``documents``.
    """
    passages: list[ContextPassage] = []
    for rank, hit in enumerate(hits, start=1):
        document = documents.get(hit.chunk.document_id)
        if document is None:
            raise ValueError(
                f"chunk {hit.chunk.id} belongs to document {hit.chunk.document_id}, "
                "which is not in the documents mapping"
            )
        title = document.metadata.get("title")
        passages.append(
            ContextPassage(
                rank=rank,
                chunk=hit.chunk,
                score=hit.score,
                source=document.source,
                label=source_label(document.source, source_root),
                title=title if isinstance(title, str) and title.strip() else None,
                pages=document.pages_of(hit.chunk.start, hit.chunk.end),
            )
        )
    return passages


def assemble_context(
    hits: Sequence[SearchHit],
    documents: Mapping[str, Document],
    char_budget: int,
    *,
    source_root: Path | None = None,
) -> AssembledContext:
    """Number ``hits`` in rank order and keep the longest prefix whose text fits the budget.

    The budget counts every character of the rendered passages (header line and chunk text) and
    the blank lines between them. The first passage that does not fit is dropped together with
    every lower-ranked one, so the model always sees the best-ranked passages and the numbers
    stay ``1..n`` without gaps. Dropped passages are returned, not silently discarded.

    Raises:
        ValueError: ``char_budget`` is not positive, or a hit's document is not in
            ``documents``.
    """
    if char_budget <= 0:
        raise ValueError(f"char_budget must be positive, got {char_budget}")
    passages = build_passages(hits, documents, source_root=source_root)

    used: list[ContextPassage] = []
    blocks: list[str] = []
    length = 0
    for passage in passages:
        block = render_passage(passage)
        added = len(block) + (len(PASSAGE_SEPARATOR) if blocks else 0)
        if length + added > char_budget:
            break
        used.append(passage)
        blocks.append(block)
        length += added
    return AssembledContext(
        passages=used,
        dropped=passages[len(used) :],
        text=PASSAGE_SEPARATOR.join(blocks),
        char_budget=char_budget,
    )
