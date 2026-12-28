"""Application settings loaded from the environment (prefix ``RAG_``) or a ``.env`` file.

Nested groups use ``__`` as the delimiter, for example ``RAG_CHUNKING__CHUNK_SIZE=800``.
"""

import re
from enum import StrEnum
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    MARKDOWN = "markdown"


class ChunkingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    chunk_size: int = Field(default=1000, gt=0, description="Maximum chunk length in characters.")
    chunk_overlap: int = Field(
        default=150, ge=0, description="Characters shared between consecutive chunks."
    )

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})"
            )
        return self


class RetrievalMethod(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"


class BM25Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    k1: float = Field(default=1.2, ge=0, allow_inf_nan=False, description="Term-count saturation.")
    b: float = Field(default=0.75, ge=0, le=1, description="Chunk-length normalization strength.")


class FusionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rrf_k: int = Field(default=60, ge=0, description="Rank offset in 1 / (rrf_k + rank).")
    candidate_depth: int = Field(
        default=50, gt=0, description="Results each retriever contributes (at least k)."
    )


class RetrievalSettings(BaseModel):
    """Which retriever ranks chunks, with the parameters of the parts it uses.

    ``bm25`` is set for the bm25 and hybrid methods and ``fusion`` for hybrid (defaults are filled
    in when omitted); parameters a method does not use are rejected. Hybrid fuses dense and BM25.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    method: RetrievalMethod = RetrievalMethod.DENSE
    bm25: BM25Settings | None = None
    fusion: FusionSettings | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_parameters(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        filled = dict(data)
        method = RetrievalMethod(filled.get("method", RetrievalMethod.DENSE))
        if method in (RetrievalMethod.BM25, RetrievalMethod.HYBRID) and filled.get("bm25") is None:
            filled["bm25"] = BM25Settings()
        if method is RetrievalMethod.HYBRID and filled.get("fusion") is None:
            filled["fusion"] = FusionSettings()
        return filled

    @model_validator(mode="after")
    def _parameters_match_method(self) -> Self:
        if self.method is RetrievalMethod.DENSE and self.bm25 is not None:
            raise ValueError("bm25 parameters apply only to the bm25 and hybrid methods")
        if self.method is not RetrievalMethod.HYBRID and self.fusion is not None:
            raise ValueError("fusion parameters apply only to the hybrid method")
        return self

    @property
    def uses_embeddings(self) -> bool:
        return self.method is not RetrievalMethod.BM25


def _check_http_url(value: str) -> str:
    value = value.strip().rstrip("/")
    if not value.startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    return value


def _blank_to_none(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    return value.strip()


def _blank_secret_to_none(value: SecretStr | None) -> SecretStr | None:
    if value is None or not value.get_secret_value().strip():
        return None
    return value


class RerankerProvider(StrEnum):
    LEXICAL_COVERAGE = "lexical_coverage"
    HTTP = "http"


class RerankServerSettings(BaseModel):
    """The rerank server of the ``http`` provider (``RAG_RERANKING__HTTP__*``).

    The default address is a local server, so passages only leave the machine when ``base_url``
    is set to a hosted service.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str | None = Field(default=None, description="Reranking model name sent to the server.")
    base_url: str = Field(
        default="http://localhost:8080/v1",
        description="API base URL; requests go to {base_url}/rerank.",
    )
    api_key: SecretStr | None = Field(
        default=None, description="Bearer token; leave unset for local servers that need none."
    )
    timeout: float = Field(default=30.0, gt=0, description="HTTP timeout in seconds.")
    max_retries: int = Field(
        default=2, ge=0, le=10, description="Retries after the first attempt on 429/5xx/network."
    )

    _http_url = field_validator("base_url")(_check_http_url)
    _blank_model_is_unset = field_validator("model")(_blank_to_none)
    _blank_api_key_is_unset = field_validator("api_key")(_blank_secret_to_none)


class RerankingSettings(BaseModel):
    """Second-stage reranking of retrieved candidates (``RAG_RERANKING__*``).

    Reranking is off unless a command asks for it (``--reranker``); this group holds the
    parameters used when it is on. ``lexical_coverage`` is a term-matching baseline, not a
    trained model; ``http`` asks the model server described by the ``http`` group, whose model
    name may stay unset until then (:func:`~rag_system.reranking.build_reranker` requires it).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: RerankerProvider = RerankerProvider.LEXICAL_COVERAGE
    candidate_depth: int = Field(
        default=20,
        gt=0,
        description="Candidates taken from the first-stage retriever and reranked (at least k).",
    )
    identifier_weight: float = Field(
        default=2.0,
        ge=0,
        allow_inf_nan=False,
        description="lexical_coverage: weight of an exact identifier match; a plain query term "
        "weighs 1.",
    )
    http: RerankServerSettings = Field(
        default=RerankServerSettings(),
        exclude=True,
        description="Left out of dumps, so an experiment record never holds a server address; "
        "the model name is in the record's retriever name.",
    )


class EmbeddingProvider(StrEnum):
    HASHING = "hashing"
    OPENAI_COMPATIBLE = "openai_compatible"


class EmbeddingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: EmbeddingProvider = EmbeddingProvider.HASHING
    model: str | None = Field(
        default=None, description="Model name sent to the provider; required for HTTP providers."
    )
    dimensions: int = Field(default=256, gt=0, description="Length of every embedding vector.")
    query_prefix: str = Field(
        default="",
        description="Text put in front of every query, for models trained with one "
        "(nomic-embed-text: 'search_query: '). Spaces count.",
    )
    document_prefix: str = Field(
        default="",
        description="Text put in front of every document chunk (nomic-embed-text: "
        "'search_document: '). Spaces count.",
    )
    base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Base URL of an OpenAI-compatible API; requests go to {base_url}/embeddings.",
    )
    api_key: SecretStr | None = Field(
        default=None, description="Bearer token; leave unset for local servers that need none."
    )
    batch_size: int = Field(default=64, gt=0, le=2048, description="Texts per HTTP request.")
    timeout: float = Field(default=30.0, gt=0, description="HTTP timeout in seconds.")
    max_retries: int = Field(
        default=3, ge=0, le=10, description="Retries after the first attempt on 429/5xx/network."
    )

    _http_url = field_validator("base_url")(_check_http_url)
    _blank_model_is_unset = field_validator("model")(_blank_to_none)
    _blank_api_key_is_unset = field_validator("api_key")(_blank_secret_to_none)

    @model_validator(mode="after")
    def _http_provider_needs_model(self) -> Self:
        if self.provider is EmbeddingProvider.OPENAI_COMPATIBLE and self.model is None:
            raise ValueError("model is required for the openai_compatible provider")
        return self


class ChatProvider(StrEnum):
    OPENAI_COMPATIBLE = "openai_compatible"


class GenerationSettings(BaseModel):
    """Chat model and context assembly for answer generation (``RAG_GENERATION__*``).

    ``model`` may stay unset until generation is used; :func:`build_chat_model` requires it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: ChatProvider = ChatProvider.OPENAI_COMPATIBLE
    model: str | None = Field(
        default=None, description="Chat model name sent to the provider (e.g. llama3.1:8b)."
    )
    judge_model: str | None = Field(
        default=None,
        description="Model that grades answers in evaluate-answers --judge, on the same server; "
        "the chat model itself when unset.",
    )
    base_url: str = Field(
        default="http://localhost:11434/v1",
        description="Base URL of an OpenAI-compatible API; requests go to "
        "{base_url}/chat/completions. The default is a local Ollama server.",
    )
    api_key: SecretStr | None = Field(
        default=None, description="Bearer token; leave unset for local servers that need none."
    )
    timeout: float = Field(default=60.0, gt=0, description="HTTP timeout in seconds.")
    max_retries: int = Field(
        default=2, ge=0, le=10, description="Retries after the first attempt on 429/5xx/network."
    )
    temperature: float = Field(
        default=0.0, ge=0, le=2, allow_inf_nan=False, description="Sampling temperature."
    )
    context_char_budget: int = Field(
        default=6000,
        gt=0,
        description="Maximum characters of numbered context passages sent with a question.",
    )
    top_k: int = Field(default=5, gt=0, le=50, description="Chunks retrieved per question.")

    _http_url = field_validator("base_url")(_check_http_url)
    _blank_model_is_unset = field_validator("model", "judge_model")(_blank_to_none)
    _blank_api_key_is_unset = field_validator("api_key")(_blank_secret_to_none)


COLLECTION_NAME: Final = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
"""Valid vector-store collection names; a name becomes part of a table name."""


def check_collection_name(value: str) -> str:
    """Return ``value`` if it is a valid collection name, else raise ``ValueError``."""
    if not COLLECTION_NAME.match(value):
        raise ValueError(
            f"invalid collection name {value!r}: lowercase letters, digits and '_', "
            "starting with a letter, at most 40 characters"
        )
    return value


class StorageBackend(StrEnum):
    MEMORY = "memory"
    PGVECTOR = "pgvector"


DEFAULT_POOL_SIZE: Final = 5
"""Most database connections one pgvector store opens; it starts with one and grows when calls
overlap."""


class StorageSettings(BaseModel):
    """Where dense retrieval keeps its vectors (``RAG_STORAGE__*``).

    ``memory`` embeds the corpus in every process. ``pgvector`` reads a collection that the
    ``index`` command filled once; it needs ``database_url`` (a PostgreSQL connection string, kept
    secret because it usually holds a password). ``evaluate`` always uses the exact in-memory
    store, whatever is set here (ADR 0012).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: StorageBackend = StorageBackend.MEMORY
    database_url: SecretStr | None = Field(
        default=None,
        description="PostgreSQL connection string (postgresql://user:password@host:port/db); "
        "required for the pgvector backend.",
    )
    collection: str = Field(
        default="default",
        description="Collection (one table) that holds the corpus vectors; one per corpus, "
        "embedding model and chunking.",
    )
    pool_size: int = Field(
        default=DEFAULT_POOL_SIZE,
        ge=1,
        le=100,
        description="Most database connections one process opens for the pgvector store; "
        "concurrent API requests beyond it wait for a free connection.",
    )

    _blank_database_url_is_unset = field_validator("database_url")(_blank_secret_to_none)
    _valid_collection = field_validator("collection")(check_collection_name)

    @model_validator(mode="after")
    def _pgvector_needs_database_url(self) -> Self:
        if self.backend is StorageBackend.PGVECTOR and self.database_url is None:
            raise ValueError(
                "database_url is required for the pgvector backend (set RAG_STORAGE__DATABASE_URL)"
            )
        return self


DEFAULT_MAX_BODY_BYTES: Final = 64 * 1024


class ApiSettings(BaseModel):
    """Limits of the HTTP API (``RAG_API__*``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_body_bytes: int = Field(
        default=DEFAULT_MAX_BODY_BYTES,
        ge=1024,
        le=10 * 1024 * 1024,
        description="Largest request body accepted; a larger one is answered with 413.",
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    api: ApiSettings = ApiSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    embeddings: EmbeddingSettings = EmbeddingSettings()
    generation: GenerationSettings = GenerationSettings()
    reranking: RerankingSettings = RerankingSettings()
    storage: StorageSettings = StorageSettings()
