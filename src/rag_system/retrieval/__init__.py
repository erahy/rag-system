"""Retrieval strategies behind one ``Retriever`` protocol."""

from rag_system.retrieval.base import Retriever
from rag_system.retrieval.dense import DenseRetriever
from rag_system.retrieval.hybrid import HybridRetriever
from rag_system.retrieval.keyword import BM25Retriever

__all__ = ["BM25Retriever", "DenseRetriever", "HybridRetriever", "Retriever"]
