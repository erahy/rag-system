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
