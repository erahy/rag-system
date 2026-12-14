"""The contract every reranker implements."""

from collections.abc import Sequence
from typing import NamedTuple, Protocol

from rag_system.models import Chunk
from rag_system.storage.base import SearchHit


class RerankedHit(NamedTuple):
    """A candidate after reranking; the first two fields line up with :class:`SearchHit`."""

    chunk: Chunk
    score: float
    """The reranker's score; higher is more relevant. Comparable only within one reranker."""
    retrieval_rank: int
    """The candidate's position in the first-stage results, starting at 1."""
    retrieval_score: float
    """The score the first-stage retriever gave the candidate."""


class Reranker(Protocol):
    """Anything that reorders the candidates a retriever returned for a query.

    ``rerank`` scores every hit in ``hits`` (the first-stage results, best first) and returns at
    most ``top_k`` of them, best first. It never adds a chunk that was not a candidate, and equal
    scores keep their first-stage order, so the result is deterministic.
    """

    @property
    def name(self) -> str: ...

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[RerankedHit]: ...
