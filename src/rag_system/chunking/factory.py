from rag_system.chunking.base import Chunker
from rag_system.chunking.fixed import FixedSizeChunker
from rag_system.chunking.markdown import MarkdownChunker
from rag_system.chunking.recursive import RecursiveChunker
from rag_system.config import ChunkingSettings, ChunkingStrategy

_STRATEGIES: dict[ChunkingStrategy, type[FixedSizeChunker | RecursiveChunker | MarkdownChunker]] = {
    ChunkingStrategy.FIXED: FixedSizeChunker,
    ChunkingStrategy.RECURSIVE: RecursiveChunker,
    ChunkingStrategy.MARKDOWN: MarkdownChunker,
}


def build_chunker(settings: ChunkingSettings) -> Chunker:
    chunker_class = _STRATEGIES[settings.strategy]
    return chunker_class(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
