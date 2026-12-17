"""The contract every retrieval strategy implements."""

from typing import Protocol

from rag_system.storage.base import MetadataFilter, SearchHit


class Retriever(Protocol):
    """Anything that ranks chunks for a query: dense, keyword (BM25) or hybrid.

    ``retrieve`` returns at most ``k`` hits, best first, ties ordered by
    :func:`~rag_system.storage.base.ranking_key`, and only chunks that satisfy every condition in
    ``where`` (see :data:`MetadataFilter`). Scores are comparable only within one retriever's
    results.
    """

    @property
    def name(self) -> str: ...

    def retrieve(
        self, query: str, k: int, where: MetadataFilter | None = None
    ) -> list[SearchHit]: ...
