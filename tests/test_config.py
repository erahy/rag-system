from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_system.config import ChunkingSettings, ChunkingStrategy, Settings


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
