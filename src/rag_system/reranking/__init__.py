"""Second-stage reranking of retrieved candidates behind one ``Reranker`` protocol."""

from rag_system.reranking.base import RerankedHit, Reranker
from rag_system.reranking.errors import (
    RerankingError,
    RerankProviderError,
    RerankResponseError,
)
from rag_system.reranking.factory import build_reranker
from rag_system.reranking.http import HttpReranker
from rag_system.reranking.lexical import LexicalCoverageReranker, query_identifiers
from rag_system.reranking.retriever import RerankingRetriever

__all__ = [
    "HttpReranker",
    "LexicalCoverageReranker",
    "RerankProviderError",
    "RerankResponseError",
    "RerankedHit",
    "Reranker",
    "RerankingError",
    "RerankingRetriever",
    "build_reranker",
    "query_identifiers",
]
