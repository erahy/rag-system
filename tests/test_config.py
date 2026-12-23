from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_system.config import (
    BM25Settings,
    ChunkingSettings,
    ChunkingStrategy,
    EmbeddingProvider,
    EmbeddingSettings,
    FusionSettings,
    RerankerProvider,
    RerankingSettings,
    RetrievalMethod,
    RetrievalSettings,
    Settings,
    StorageBackend,
    StorageSettings,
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
    assert (embeddings.query_prefix, embeddings.document_prefix) == ("", "")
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


def test_quoted_prefixes_in_an_env_file_keep_their_trailing_space(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        'RAG_EMBEDDINGS__QUERY_PREFIX="search_query: "\n'
        'RAG_EMBEDDINGS__DOCUMENT_PREFIX="search_document: "\n',
        encoding="utf-8",
    )
    embeddings = Settings(_env_file=env_file).embeddings
    assert embeddings.query_prefix == "search_query: "
    assert embeddings.document_prefix == "search_document: "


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


class TestRetrievalSettings:
    def test_dense_by_default_without_keyword_or_fusion_parameters(self) -> None:
        settings = RetrievalSettings()
        assert settings.method is RetrievalMethod.DENSE
        assert (settings.bm25, settings.fusion) == (None, None)
        assert settings.uses_embeddings

    def test_methods_get_default_parameters_for_the_parts_they_use(self) -> None:
        bm25 = RetrievalSettings(method=RetrievalMethod.BM25)
        assert bm25.bm25 == BM25Settings(k1=1.2, b=0.75)
        assert bm25.fusion is None
        assert not bm25.uses_embeddings

        hybrid = RetrievalSettings.model_validate({"method": "hybrid", "fusion": {"rrf_k": 10}})
        assert hybrid.bm25 == BM25Settings()
        assert hybrid.fusion == FusionSettings(rrf_k=10, candidate_depth=50)
        assert hybrid.uses_embeddings

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({"bm25": {"k1": 1.0}}, "bm25 parameters apply only"),
            ({"method": "bm25", "fusion": {}}, "fusion parameters apply only"),
            ({"method": "bm25", "bm25": {"b": 1.5}}, "less than or equal to 1"),
            ({"method": "hybrid", "fusion": {"candidate_depth": 0}}, "greater than 0"),
            ({"method": "sparse"}, "not a valid RetrievalMethod"),
        ],
    )
    def test_invalid_combinations_are_rejected(
        self, values: dict[str, object], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            RetrievalSettings.model_validate(values)


class TestRerankingSettings:
    def test_defaults_to_the_lexical_baseline(self) -> None:
        settings = Settings(_env_file=None).reranking
        assert settings == RerankingSettings(
            provider=RerankerProvider.LEXICAL_COVERAGE, candidate_depth=20, identifier_weight=2.0
        )

    def test_reads_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RAG_RERANKING__CANDIDATE_DEPTH", "40")
        monkeypatch.setenv("RAG_RERANKING__IDENTIFIER_WEIGHT", "0")
        settings = Settings(_env_file=None).reranking
        assert (settings.candidate_depth, settings.identifier_weight) == (40, 0.0)

    def test_the_rerank_server_is_read_from_the_environment_but_never_dumped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RAG_RERANKING__PROVIDER", "http")
        monkeypatch.setenv("RAG_RERANKING__HTTP__MODEL", " rerank-model ")
        monkeypatch.setenv("RAG_RERANKING__HTTP__BASE_URL", "http://rerank.test/v1/")
        monkeypatch.setenv("RAG_RERANKING__HTTP__API_KEY", "")
        settings = Settings(_env_file=None).reranking
        assert settings.provider is RerankerProvider.HTTP
        assert (settings.http.model, settings.http.api_key) == ("rerank-model", None)
        assert settings.http.base_url == "http://rerank.test/v1"
        assert settings.model_dump(mode="json") == {
            "provider": "http",
            "candidate_depth": 20,
            "identifier_weight": 2.0,
        }

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({"candidate_depth": 0}, "greater than 0"),
            ({"identifier_weight": -1}, "greater than or equal to 0"),
            ({"identifier_weight": float("inf")}, "finite"),
            ({"provider": "cross_encoder"}, "lexical_coverage"),
            ({"http": {"base_url": "localhost:8080"}}, "must start with http"),
            ({"http": {"max_retries": 11}}, "less than or equal to 10"),
            ({"model": "some-model"}, "Extra inputs are not permitted"),
        ],
    )
    def test_invalid_values_are_rejected(self, values: dict[str, object], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            RerankingSettings.model_validate(values)


class TestStorageSettings:
    def test_defaults_to_the_memory_backend(self) -> None:
        settings = Settings(_env_file=None).storage
        assert settings == StorageSettings(
            backend=StorageBackend.MEMORY, database_url=None, collection="default", pool_size=5
        )

    def test_body_limit_default_and_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert Settings(_env_file=None).api.max_body_bytes == 65536
        monkeypatch.setenv("RAG_API__MAX_BODY_BYTES", "2048")
        assert Settings(_env_file=None).api.max_body_bytes == 2048

    @pytest.mark.parametrize("size", ["0", "1023", "10485761"])
    def test_body_limit_out_of_range_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, size: str
    ) -> None:
        monkeypatch.setenv("RAG_API__MAX_BODY_BYTES", size)
        with pytest.raises(ValidationError, match="max_body_bytes"):
            Settings(_env_file=None)

    def test_reads_the_pool_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RAG_STORAGE__POOL_SIZE", "12")
        assert Settings(_env_file=None).storage.pool_size == 12

    @pytest.mark.parametrize("size", [0, -1, 101])
    def test_pool_size_out_of_range_is_rejected(self, size: int) -> None:
        with pytest.raises(ValidationError, match="pool_size"):
            StorageSettings.model_validate({"pool_size": size})

    def test_reads_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RAG_STORAGE__BACKEND", "pgvector")
        monkeypatch.setenv("RAG_STORAGE__DATABASE_URL", "postgresql://u:pw-secret@db:5432/rag")
        monkeypatch.setenv("RAG_STORAGE__COLLECTION", "driftwood_md300")
        settings = Settings(_env_file=None)
        storage = settings.storage
        assert storage.backend is StorageBackend.PGVECTOR
        assert storage.collection == "driftwood_md300"
        assert storage.database_url is not None
        assert storage.database_url.get_secret_value() == "postgresql://u:pw-secret@db:5432/rag"
        assert "pw-secret" not in repr(settings)
        assert "pw-secret" not in str(settings.model_dump())

    @pytest.mark.parametrize("url", [None, "", "   "])
    def test_pgvector_needs_a_database_url(self, url: str | None) -> None:
        with pytest.raises(ValidationError, match="RAG_STORAGE__DATABASE_URL"):
            StorageSettings.model_validate({"backend": "pgvector", "database_url": url})

    def test_memory_backend_ignores_a_missing_url(self) -> None:
        assert StorageSettings(backend=StorageBackend.MEMORY).database_url is None

    @pytest.mark.parametrize(
        "name", ["", "Default", "1st", "with-dash", "a b", "x" * 41, "drop;table", "ü"]
    )
    def test_invalid_collection_names_are_rejected(self, name: str) -> None:
        with pytest.raises(ValidationError, match="invalid collection name"):
            StorageSettings(collection=name)

    @pytest.mark.parametrize("name", ["a", "driftwood_v2", "c" + "9" * 39])
    def test_valid_collection_names(self, name: str) -> None:
        assert StorageSettings(collection=name).collection == name

    def test_unknown_backend_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="memory"):
            StorageSettings.model_validate({"backend": "sqlite"})
