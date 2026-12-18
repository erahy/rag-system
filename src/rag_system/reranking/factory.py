from rag_system.config import RerankerProvider, RerankingSettings
from rag_system.reranking.base import Reranker
from rag_system.reranking.http import HttpReranker
from rag_system.reranking.lexical import LexicalCoverageReranker


def build_reranker(settings: RerankingSettings) -> Reranker:
    """Create the configured reranker. An :class:`HttpReranker` should be closed after use.

    Raises:
        ValueError: the ``http`` provider is selected and no model name is set.
    """
    match settings.provider:
        case RerankerProvider.LEXICAL_COVERAGE:
            return LexicalCoverageReranker(identifier_weight=settings.identifier_weight)
        case RerankerProvider.HTTP:
            server = settings.http
            if server.model is None:
                raise ValueError("the http reranker needs RAG_RERANKING__HTTP__MODEL")
            return HttpReranker(
                model=server.model,
                base_url=server.base_url,
                api_key=server.api_key,
                timeout=server.timeout,
                max_retries=server.max_retries,
            )
