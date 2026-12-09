"""Application settings loaded from the environment (prefix ``RAG_``) or a ``.env`` file.

Nested groups use ``__`` as the delimiter, for example ``RAG_CHUNKING__CHUNK_SIZE=800``.
"""

from enum import StrEnum
from typing import Self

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

    @field_validator("base_url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return value

    @field_validator("model")
    @classmethod
    def _blank_model_is_unset(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value.strip()

    @field_validator("api_key")
    @classmethod
    def _blank_api_key_is_unset(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None or not value.get_secret_value().strip():
            return None
        return value

    @model_validator(mode="after")
    def _http_provider_needs_model(self) -> Self:
        if self.provider is EmbeddingProvider.OPENAI_COMPATIBLE and self.model is None:
            raise ValueError("model is required for the openai_compatible provider")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    chunking: ChunkingSettings = ChunkingSettings()
    embeddings: EmbeddingSettings = EmbeddingSettings()
