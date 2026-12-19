"""Turns files into normalized :class:`~rag_system.models.Document` objects."""

from dataclasses import dataclass, field
from pathlib import Path

from rag_system.ingestion.errors import DocumentLoadError, EmptyDocumentError, IngestionError
from rag_system.ingestion.normalize import normalize_pages, normalize_text
from rag_system.ingestion.registry import LoaderRegistry, default_registry
from rag_system.models import Document


@dataclass(frozen=True)
class IngestFailure:
    path: Path
    error_type: str
    message: str

    @classmethod
    def from_error(cls, error: IngestionError) -> "IngestFailure":
        return cls(path=error.path, error_type=type(error).__name__, message=error.reason)


@dataclass(frozen=True)
class IngestResult:
    documents: list[Document] = field(default_factory=list)
    failures: list[IngestFailure] = field(default_factory=list)


def source_for(path: Path) -> str:
    """Canonical source string: absolute POSIX path, so ids do not depend on the cwd."""
    return path.resolve().as_posix()


def load_document(path: Path, registry: LoaderRegistry | None = None) -> Document:
    """Load and normalize one file. Raises an :class:`IngestionError` subclass on failure."""
    if registry is None:
        registry = default_registry()
    if not path.is_file():
        raise DocumentLoadError(path, "not a file")
    loader = registry.loader_for(path)
    extracted = loader.load(path)
    page_starts: tuple[int, ...] = ()
    if extracted.pages:
        text, page_starts = normalize_pages(extracted.pages)
    else:
        text = normalize_text(extracted.text)
    if not text:
        raise EmptyDocumentError(path)
    return Document.create(
        source=source_for(path),
        media_type=loader.media_type,
        text=text,
        metadata=extracted.metadata,
        page_starts=page_starts,
    )


def _is_hidden(path: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def ingest_directory(
    root: Path, registry: LoaderRegistry | None = None, *, recursive: bool = True
) -> IngestResult:
    """Load every file under ``root`` in sorted order, collecting per-file failures.

    Hidden files and directories (names starting with ``.``, such as ``.git`` or
    ``.venv``) are skipped. Other files with unsupported extensions are reported as
    failures, not silently skipped.
    """
    if not root.is_dir():
        raise NotADirectoryError(f"{root} is not a directory")
    if registry is None:
        registry = default_registry()
    candidates = root.rglob("*") if recursive else root.iterdir()
    result = IngestResult()
    for path in sorted(p for p in candidates if p.is_file() and not _is_hidden(p, root)):
        try:
            result.documents.append(load_document(path, registry))
        except IngestionError as error:
            result.failures.append(IngestFailure.from_error(error))
    return result


def ingest_path(path: Path, registry: LoaderRegistry | None = None) -> IngestResult:
    """Ingest a single file or a whole directory."""
    if path.is_dir():
        return ingest_directory(path, registry)
    try:
        return IngestResult(documents=[load_document(path, registry)])
    except IngestionError as error:
        return IngestResult(failures=[IngestFailure.from_error(error)])
