"""Document ingestion: format loaders, normalization, file and directory ingest."""

from rag_system.ingestion.errors import (
    DocumentLoadError,
    EmptyDocumentError,
    IngestionError,
    UnsupportedFormatError,
)
from rag_system.ingestion.loaders import ExtractedText, Loader
from rag_system.ingestion.normalize import normalize_text
from rag_system.ingestion.pipeline import (
    IngestFailure,
    IngestResult,
    ingest_directory,
    ingest_path,
    load_document,
)
from rag_system.ingestion.registry import LoaderRegistry, default_registry

__all__ = [
    "DocumentLoadError",
    "EmptyDocumentError",
    "ExtractedText",
    "IngestFailure",
    "IngestResult",
    "IngestionError",
    "Loader",
    "LoaderRegistry",
    "UnsupportedFormatError",
    "default_registry",
    "ingest_directory",
    "ingest_path",
    "load_document",
    "normalize_text",
]
