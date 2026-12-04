from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_system.config import (
    ChunkingSettings,
    ChunkingStrategy,
    EmbeddingProvider,
    EmbeddingSettings,
    Settings,
)


def test_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.chunking == ChunkingSettings(
        strategy=ChunkingStrategy.RECURSIVE, chunk_size=1000, chunk_overlap=150
    )


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CHUNKING__STRATEGY", "markdown")
    monkeypatch.setenv("RAG_CHUNKING__CHUNK_SIZE", "400")
    monkeypatch.setenv("RAG_CHUNKING__CHUNK_OVERLAP", "40")

    chunking = Settings(_env_file=None).chunking

    assert chunking.strategy is ChunkingStrategy.MARKDOWN
    assert chunking.chunk_size == 400
    assert chunking.chunk_overlap == 40


def test_reads_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("RAG_CHUNKING__STRATEGY=fixed\nRAG_CHUNKING__CHUNK_SIZE=300\n")

    chunking = Settings(_env_file=env_file).chunking

    assert chunking.strategy is ChunkingStrategy.FIXED
    assert chunking.chunk_size == 300


@pytest.mark.parametrize(("size", "overlap"), [(100, 100), (100, 150)])
def test_overlap_must_be_smaller_than_size(size: int, overlap: int) -> None:
    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkingSettings(chunk_size=size, chunk_overlap=overlap)


def test_invalid_overlap_from_environment_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CHUNKING__CHUNK_SIZE", "100")
    monkeypatch.setenv("RAG_CHUNKING__CHUNK_OVERLAP", "100")
    with pytest.raises(ValidationError, match="must be smaller than"):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "values",
    [
        {"chunk_size": 0},
        {"chunk_size": -5},
        {"chunk_overlap": -1},
        {"strategy": "semantic"},
        {"unknown": 1},
    ],
)
def test_invalid_values_are_rejected(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChunkingSettings.model_validate(values)


def test_embedding_defaults() -> None:
    embeddings = Settings(_env_file=None).embeddings
    assert embeddings.provider is EmbeddingProvider.HASHING
    assert embeddings.dimensions == 256
    assert embeddings.model is None
    assert embeddings.api_key is None
    assert embeddings.base_url == "https://api.openai.com/v1"
    assert (embeddings.batch_size, embeddings.timeout, embeddings.max_retries) == (64, 30.0, 3)


def test_embedding_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDINGS__PROVIDER", "openai_compatible")
    monkeypatch.setenv("RAG_EMBEDDINGS__MODEL", "text-embedding-3-small")
    monkeypatch.setenv("RAG_EMBEDDINGS__DIMENSIONS", "1536")
    monkeypatch.setenv("RAG_EMBEDDINGS__BASE_URL", "http://localhost:8000/v1/")
    monkeypatch.setenv("RAG_EMBEDDINGS__API_KEY", "sk-secret")
    monkeypatch.setenv("RAG_EMBEDDINGS__BATCH_SIZE", "16")
    monkeypatch.setenv("RAG_EMBEDDINGS__TIMEOUT", "5.5")
    monkeypatch.setenv("RAG_EMBEDDINGS__MAX_RETRIES", "0")

    embeddings = Settings(_env_file=None).embeddings

    assert embeddings.provider is EmbeddingProvider.OPENAI_COMPATIBLE
    assert embeddings.model == "text-embedding-3-small"
    assert embeddings.dimensions == 1536
    assert embeddings.base_url == "http://localhost:8000/v1"
    assert embeddings.api_key is not None
    assert embeddings.api_key.get_secret_value() == "sk-secret"
    assert (embeddings.batch_size, embeddings.timeout, embeddings.max_retries) == (16, 5.5, 0)


def test_api_key_is_hidden_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDINGS__API_KEY", "sk-secret")
    settings = Settings(_env_file=None)
    assert "sk-secret" not in repr(settings)
    assert "sk-secret" not in str(settings.model_dump())


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_api_key_and_model_are_unset(value: str) -> None:
    embeddings = EmbeddingSettings.model_validate({"api_key": value, "model": value})
    assert embeddings.api_key is None
    assert embeddings.model is None


def test_openai_compatible_provider_requires_model() -> None:
    with pytest.raises(ValidationError, match="model is required"):
        EmbeddingSettings(provider=EmbeddingProvider.OPENAI_COMPATIBLE)


@pytest.mark.parametrize(
    "values",
    [
        {"provider": "sentence_transformers"},
        {"dimensions": 0},
        {"batch_size": 0},
        {"batch_size": 5000},
        {"timeout": 0},
        {"max_retries": -1},
        {"base_url": "localhost:11434/v1"},
        {"unknown": 1},
    ],
)
def test_invalid_embedding_values_are_rejected(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EmbeddingSettings.model_validate(values)
