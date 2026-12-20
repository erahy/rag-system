"""What the outside world calls a document: its label, its title, and filters on both.

Chunks carry only chunk metadata, so a vector store cannot match a document's source, media type or
title. :func:`resolve_filter` looks those conditions up in the loaded documents and turns them into
the ids of the documents that satisfy them, which every store can match (ADR 0017).
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

from rag_system.models import Document, MetadataValue
from rag_system.storage.base import DOCUMENT_ID_KEY, MetadataFilter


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


def document_title(document: Document) -> str | None:
    """The title the document's format provides, or ``None`` if it is missing or blank."""
    title = document.metadata.get("title")
    return title if isinstance(title, str) and title.strip() else None


_DOCUMENT_FIELDS: Final[dict[str, Callable[[Document, Path | None], MetadataValue]]] = {
    "source": lambda document, root: source_label(document.source, root),
    "media_type": lambda document, _: document.media_type,
    "title": lambda document, _: document_title(document),
}


def resolve_filter(
    where: MetadataFilter | None,
    documents: Mapping[str, Document],
    *,
    source_root: Path | None = None,
) -> MetadataFilter | None:
    """Replace the conditions on document fields in ``where`` with one on ``document_id``.

    ``source`` (the label relative to ``source_root``), ``media_type`` and ``title`` are document
    fields and hide chunk metadata of the same name; a ``title`` of ``None`` selects documents
    without one. Other conditions are returned as they are, for the store to match on chunks. When
    no document satisfies the document conditions, the result matches nothing.
    """
    if not where or not where.keys() & _DOCUMENT_FIELDS.keys():
        return where
    wanted = {key: value for key, value in where.items() if key in _DOCUMENT_FIELDS}
    ids = frozenset(
        document.id
        for document in documents.values()
        if all(_DOCUMENT_FIELDS[key](document, source_root) == wanted[key] for key in wanted)
    )
    if DOCUMENT_ID_KEY in where:
        given = where[DOCUMENT_ID_KEY]
        ids &= given if isinstance(given, frozenset) else {given}
    rest = {key: value for key, value in where.items() if key not in _DOCUMENT_FIELDS}
    return {**rest, DOCUMENT_ID_KEY: ids}
