import pytest
from pydantic import SecretStr

from rag_system.config import EmbeddingProvider, EmbeddingSettings, Settings
from rag_system.embeddings import HashingEmbedder, OpenAICompatibleEmbedder, build_embedder


def test_default_settings_build_hashing_embedder() -> None:
    embedder = build_embedder(Settings(_env_file=None).embeddings)
    assert isinstance(embedder, HashingEmbedder)
    assert embedder.dimensions == 256


def test_builds_openai_compatible_embedder_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_EMBEDDINGS__PROVIDER", "openai_compatible")
    monkeypatch.setenv("RAG_EMBEDDINGS__MODEL", "nomic-embed-text")
    monkeypatch.setenv("RAG_EMBEDDINGS__DIMENSIONS", "768")
    monkeypatch.setenv("RAG_EMBEDDINGS__BASE_URL", "http://localhost:11434/v1")

    embedder = build_embedder(Settings(_env_file=None).embeddings)

    assert isinstance(embedder, OpenAICompatibleEmbedder)
    assert embedder.model_name == "nomic-embed-text"
    assert embedder.dimensions == 768
    embedder.close()


def test_factory_rejects_settings_without_model() -> None:
    settings = EmbeddingSettings.model_construct(
        provider=EmbeddingProvider.OPENAI_COMPATIBLE, model=None
    )
    with pytest.raises(ValueError, match="model is required"):
        build_embedder(settings)


def test_hashing_embedder_ignores_http_options() -> None:
    settings = EmbeddingSettings(dimensions=32, model="ignored", api_key=SecretStr("unused"))
    embedder = build_embedder(settings)
    assert isinstance(embedder, HashingEmbedder)
    assert embedder.dimensions == 32


def test_prefixes_reach_the_openai_compatible_embedder() -> None:
    settings = EmbeddingSettings(
        provider=EmbeddingProvider.OPENAI_COMPATIBLE,
        model="nomic-embed-text",
        query_prefix="search_query: ",
        document_prefix="search_document: ",
    )
    embedder = build_embedder(settings)
    assert isinstance(embedder, OpenAICompatibleEmbedder)
    assert embedder.model_name == (
        "nomic-embed-text[query='search_query: ',document='search_document: ']"
    )
    embedder.close()
