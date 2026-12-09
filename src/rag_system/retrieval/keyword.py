"""Keyword retrieval: Okapi BM25 over an in-memory inverted index.

For a query with distinct terms ``t`` and a chunk ``d``::

    score(d) = sum_t idf(t) * f(t, d) * (k1 + 1) / (f(t, d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t)   = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

``f(t, d)`` is the term's count in the chunk, ``|d|`` the chunk's length in tokens, ``N`` the
number of indexed chunks, ``avgdl`` their mean length and ``df(t)`` how many contain ``t``. This
idf (the Lucene variant) is always positive, so a chunk scores above zero exactly when it shares
a term with the query. Chunks that share none are not returned: a zero score carries no ranking
information, and returning them would fill the result list with arbitrary chunks.

Collection statistics (``N``, ``avgdl``, ``df``) cover the whole index; a metadata filter
restricts which chunks are returned, not how they are scored. A repeated query term counts once.
"""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from rag_system.models import Chunk
from rag_system.storage.base import MetadataFilter, SearchHit, matches

_TERM = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """NFKC-normalize, casefold and split on everything that is not a letter or a digit.

    No stemming and no stop words: exact identifiers, versions and error codes stay intact
    (``E1042``, ``v2``), and ``max_retries`` becomes ``max`` and ``retries``.
    """
    return _TERM.findall(unicodedata.normalize("NFKC", text).casefold())


class BM25Retriever:
    """Ranks indexed chunks by BM25; see the module docstring for the formula and choices."""

    def __init__(self, *, k1: float = 1.2, b: float = 0.75) -> None:
        if not (math.isfinite(k1) and k1 >= 0):
            raise ValueError(f"k1 must be a finite number >= 0, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be between 0 and 1, got {b}")
        self._k1 = k1
        self._b = b
        self._chunks: dict[str, Chunk] = {}
        self._lengths: dict[str, int] = {}
        self._postings: dict[str, dict[str, int]] = {}
        self._total_length = 0

    @property
    def name(self) -> str:
        return f"bm25:k1={self._k1:g},b={self._b:g}"

    def __len__(self) -> int:
        return len(self._chunks)

    def index(self, chunks: Sequence[Chunk]) -> int:
        """Add ``chunks`` to the index (upsert by chunk id); returns how many were indexed."""
        for chunk in chunks:
            if chunk.id in self._chunks:
                self._remove(chunk.id)
            counts = Counter(tokenize(chunk.text))
            self._chunks[chunk.id] = chunk
            self._lengths[chunk.id] = counts.total()
            self._total_length += counts.total()
            for term, count in counts.items():
                self._postings.setdefault(term, {})[chunk.id] = count
        return len(chunks)

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        """The ``k`` best-scoring chunks that contain at least one query term, best first.

        A query with no letter or digit (e.g. ``"?"``) matches nothing and returns no hits.

        Raises:
            ValueError: ``query`` is empty or whitespace, or ``k`` is not positive.
        """
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        if not self._total_length:
            return []

        count = len(self._chunks)
        average_length = self._total_length / count
        allowed: dict[str, bool] = {}
        contributions: dict[str, list[float]] = {}
        for term in dict.fromkeys(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            frequency = len(postings)
            idf = math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for chunk_id, term_count in postings.items():
                if chunk_id not in allowed:
                    allowed[chunk_id] = matches(self._chunks[chunk_id], where)
                if not allowed[chunk_id]:
                    continue
                norm = 1 - self._b + self._b * self._lengths[chunk_id] / average_length
                weight = term_count * (self._k1 + 1) / (term_count + self._k1 * norm)
                contributions.setdefault(chunk_id, []).append(idf * weight)

        hits = [
            SearchHit(self._chunks[chunk_id], math.fsum(parts))
            for chunk_id, parts in contributions.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.chunk.id))
        return hits[:k]

    def _remove(self, chunk_id: str) -> None:
        for term in Counter(tokenize(self._chunks[chunk_id].text)):
            postings = self._postings[term]
            del postings[chunk_id]
            if not postings:
                del self._postings[term]
        self._total_length -= self._lengths.pop(chunk_id)
        del self._chunks[chunk_id]
