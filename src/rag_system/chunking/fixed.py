from rag_system.chunking.base import Span, build_chunks, validate_window
from rag_system.models import Chunk, Document


class FixedSizeChunker:
    """Character windows of ``chunk_size`` that start every ``chunk_size - chunk_overlap``.

    Windows ignore word boundaries. Leading and trailing whitespace is trimmed from each
    window, so a chunk can be slightly shorter than the window it came from.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int = 0) -> None:
        validate_window(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def windows(self, length: int) -> list[Span]:
        step = self.chunk_size - self.chunk_overlap
        spans: list[Span] = []
        start = 0
        while start < length:
            end = min(start + self.chunk_size, length)
            spans.append(Span(start, end))
            if end == length:
                break
            start += step
        return spans

    def chunk(self, document: Document) -> list[Chunk]:
        return build_chunks(document, self.windows(len(document.text)))
