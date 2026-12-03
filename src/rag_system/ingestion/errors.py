from pathlib import Path


class IngestionError(Exception):
    """Base class for per-file ingestion failures. ``path`` is the file that failed."""

    def __init__(self, path: Path, message: str) -> None:
        super().__init__(f"{path}: {message}")
        self.path = path
        self.reason = message


class UnsupportedFormatError(IngestionError):
    def __init__(self, path: Path, supported: list[str]) -> None:
        extension = path.suffix.lower() or "(no extension)"
        super().__init__(
            path,
            f"unsupported file type {extension!r}; supported: {', '.join(supported)}",
        )
        self.extension = extension


class DocumentLoadError(IngestionError):
    """The file has a supported type but could not be read or parsed."""


class EmptyDocumentError(IngestionError):
    """The file was parsed but contains no text after normalization."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, "no extractable text after normalization")
