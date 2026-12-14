"""A lexical baseline reranker: how much of the query does a candidate chunk contain?

This is a deterministic term-matching heuristic. It is not a neural or cross-encoder model and
learns nothing; it exists so that the reranking stage can be wired, tested and measured before a
model-backed reranker is available, and as the floor such a model has to beat.

For a query with distinct terms ``T`` (the BM25 tokenizer: casefolded runs of letters and digits)
and identifiers ``I``, a candidate chunk ``d`` scores::

    score(d) = (|{t in T : t in d}| + w * |{i in I : i in d}|) / (|T| + w * |I|)

``w`` is ``identifier_weight``. The score is in [0, 1]; a query with no term scores every
candidate 0. Candidates with equal scores keep their first-stage order.

An identifier is a whitespace-separated piece of the query, without surrounding punctuation, that
contains a digit or an underscore, starts with a hyphen, or has a dot between two word characters:
``E1042``, ``wal_autocheckpoint``, ``--max-jobs``, ``driftwood.toml``, ``3.0.0``. It is in a
chunk when it occurs there exactly (after NFKC and casefolding) and is not part of a longer word:
``3.0.0`` is not in ``3.0.0b1``. An identifier's letters and digits also count as plain terms, so
a chunk that contains ``max`` and ``jobs`` apart gets the term credit but not the identifier's.

Known weaknesses, kept on purpose because this is a baseline: no idf (``the`` counts as much as
``lease``), no stemming, no term frequency and no notion of meaning.
"""

import math
import re
import unicodedata
from collections.abc import Sequence

from rag_system.reranking.base import RerankedHit
from rag_system.retrieval.keyword import tokenize
from rag_system.storage.base import SearchHit

_SURROUNDING_PUNCTUATION = "`\"'()[]{}<>,;:!?"
_IDENTIFIER_MARK = re.compile(r"\d|_|^-|\w\.\w")
_LETTER_OR_DIGIT = re.compile(r"[^\W_]")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def query_identifiers(query: str) -> list[str]:
    """The distinct identifiers in ``query``, normalized, in order of first appearance."""
    found: dict[str, None] = {}
    for piece in _normalize(query).split():
        piece = piece.strip(_SURROUNDING_PUNCTUATION).rstrip(".")
        if _LETTER_OR_DIGIT.search(piece) and _IDENTIFIER_MARK.search(piece):
            found[piece] = None
    return list(found)


class LexicalCoverageReranker:
    """Reranks by query-term and identifier coverage; see the module docstring for the formula."""

    def __init__(self, *, identifier_weight: float = 2.0) -> None:
        if not (math.isfinite(identifier_weight) and identifier_weight >= 0):
            raise ValueError(
                f"identifier_weight must be a finite number >= 0, got {identifier_weight}"
            )
        self._identifier_weight = identifier_weight

    @property
    def name(self) -> str:
        return f"lexical-coverage:idw={self._identifier_weight:g}"

    def rerank(self, query: str, hits: Sequence[SearchHit], top_k: int) -> list[RerankedHit]:
        """The ``top_k`` candidates with the highest coverage, best first.

        Raises:
            ValueError: ``query`` is empty or whitespace, or ``top_k`` is not positive.
        """
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}")
        terms = list(dict.fromkeys(tokenize(query)))
        identifiers = [
            re.compile(rf"(?<!\w){re.escape(identifier)}(?!\w)")
            for identifier in query_identifiers(query)
        ]
        total = len(terms) + self._identifier_weight * len(identifiers)

        reranked: list[RerankedHit] = []
        for rank, hit in enumerate(hits, start=1):
            score = 0.0
            if total:
                text = _normalize(hit.chunk.text)
                chunk_terms = set(tokenize(text))
                matched_terms = sum(term in chunk_terms for term in terms)
                matched_identifiers = sum(
                    pattern.search(text) is not None for pattern in identifiers
                )
                score = (matched_terms + self._identifier_weight * matched_identifiers) / total
            reranked.append(RerankedHit(hit.chunk, score, rank, hit.score))
        reranked.sort(key=lambda item: (-item.score, item.retrieval_rank))
        return reranked[:top_k]
