from rag_system.config import EmbeddingProvider, EmbeddingSettings
from rag_system.embeddings.base import Embedder
from rag_system.embeddings.hashing import HashingEmbedder
from rag_system.embeddings.openai_compatible import OpenAICompatibleEmbedder


def build_embedder(settings: EmbeddingSettings) -> Embedder:
    """Create the configured embedder. HTTP embedders hold a connection pool: close them."""
    match settings.provider:
        case EmbeddingProvider.HASHING:
            return HashingEmbedder(dimensions=settings.dimensions)
        case EmbeddingProvider.OPENAI_COMPATIBLE:
            if settings.model is None:
                raise ValueError("model is required for the openai_compatible provider")
            return OpenAICompatibleEmbedder(
                model=settings.model,
                dimensions=settings.dimensions,
                query_prefix=settings.query_prefix,
                document_prefix=settings.document_prefix,
                base_url=settings.base_url,
                api_key=settings.api_key,
                batch_size=settings.batch_size,
                timeout=settings.timeout,
                max_retries=settings.max_retries,
            )
