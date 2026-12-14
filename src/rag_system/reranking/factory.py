from rag_system.config import RerankerProvider, RerankingSettings
from rag_system.reranking.base import Reranker
from rag_system.reranking.lexical import LexicalCoverageReranker


def build_reranker(settings: RerankingSettings) -> Reranker:
    """Create the configured reranker."""
    match settings.provider:
        case RerankerProvider.LEXICAL_COVERAGE:
            return LexicalCoverageReranker(identifier_weight=settings.identifier_weight)
