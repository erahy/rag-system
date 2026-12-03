from pathlib import Path

from rag_system.ingestion.errors import UnsupportedFormatError
from rag_system.ingestion.loaders import HtmlLoader, Loader, MarkdownLoader, PdfLoader, TextLoader


def _normalize_extension(extension: str) -> str:
    extension = extension.lower()
    if not extension.startswith("."):
        extension = f".{extension}"
    if extension == ".":
        raise ValueError("extension must not be empty")
    return extension


class LoaderRegistry:
    """Maps lowercase file extensions (``.md``) to loaders."""

    def __init__(self) -> None:
        self._loaders: dict[str, Loader] = {}

    def register(self, extension: str, loader: Loader, *, replace: bool = False) -> None:
        key = _normalize_extension(extension)
        if key in self._loaders and not replace:
            raise ValueError(f"a loader is already registered for {key!r}")
        self._loaders[key] = loader

    @property
    def extensions(self) -> list[str]:
        return sorted(self._loaders)

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in self._loaders

    def loader_for(self, path: Path) -> Loader:
        try:
            return self._loaders[path.suffix.lower()]
        except KeyError:
            raise UnsupportedFormatError(path, self.extensions) from None


def default_registry() -> LoaderRegistry:
    registry = LoaderRegistry()
    text, markdown, html = TextLoader(), MarkdownLoader(), HtmlLoader()
    registry.register(".txt", text)
    registry.register(".md", markdown)
    registry.register(".markdown", markdown)
    registry.register(".html", html)
    registry.register(".htm", html)
    registry.register(".pdf", PdfLoader())
    return registry
