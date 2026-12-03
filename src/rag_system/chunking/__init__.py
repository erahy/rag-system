"""Chunking strategies that split documents into spans with exact character offsets."""

from rag_system.chunking.base import Chunker, Span
from rag_system.chunking.factory import build_chunker
from rag_system.chunking.fixed import FixedSizeChunker
from rag_system.chunking.markdown import HEADING_PATH_KEY, MarkdownChunker
from rag_system.chunking.recursive import RecursiveChunker

__all__ = [
    "HEADING_PATH_KEY",
    "Chunker",
    "FixedSizeChunker",
    "MarkdownChunker",
    "RecursiveChunker",
    "Span",
    "build_chunker",
]
