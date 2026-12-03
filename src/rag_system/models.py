"""Core domain models shared by every pipeline stage."""

import hashlib
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

type MetadataValue = str | int | float | bool | None
type Metadata = dict[str, MetadataValue]

_ID_LENGTH = 32


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def content_hash(text: str) -> str:
    return _digest(text)


def document_id(source: str, text_hash: str) -> str:
    return _digest(f"document\x00{source}\x00{text_hash}")[:_ID_LENGTH]


def chunk_id(doc_id: str, start: int, end: int) -> str:
    return _digest(f"chunk\x00{doc_id}\x00{start}\x00{end}")[:_ID_LENGTH]


class Document(BaseModel):
    """A loaded source file. ``text`` is the normalized text every chunk offset refers to."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    source: str
    media_type: str
    content_hash: str
    text: str
    metadata: Metadata = Field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        source: str,
        media_type: str,
        text: str,
        metadata: Metadata | None = None,
    ) -> Self:
        text_hash = content_hash(text)
        return cls(
            id=document_id(source, text_hash),
            source=source,
            media_type=media_type,
            content_hash=text_hash,
            text=text,
            metadata=dict(metadata or {}),
        )

    @model_validator(mode="after")
    def _ids_match_content(self) -> Self:
        expected_hash = content_hash(self.text)
        if self.content_hash != expected_hash:
            raise ValueError("content_hash does not match text")
        if self.id != document_id(self.source, expected_hash):
            raise ValueError("id does not match source and content_hash")
        return self


class Chunk(BaseModel):
    """A contiguous span of a document's text: ``document.text[start:end] == text``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    document_id: str
    index: int = Field(ge=0)
    text: str
    start: int = Field(ge=0)
    end: int
    metadata: Metadata = Field(default_factory=dict)

    @classmethod
    def from_span(
        cls,
        document: Document,
        *,
        index: int,
        start: int,
        end: int,
        metadata: Metadata | None = None,
    ) -> Self:
        if not 0 <= start < end <= len(document.text):
            raise ValueError(
                f"invalid span [{start}, {end}) for document of length {len(document.text)}"
            )
        return cls(
            id=chunk_id(document.id, start, end),
            document_id=document.id,
            index=index,
            text=document.text[start:end],
            start=start,
            end=end,
            metadata=dict(metadata or {}),
        )

    @model_validator(mode="after")
    def _span_matches_text(self) -> Self:
        if self.end - self.start != len(self.text):
            raise ValueError("end - start must equal len(text)")
        if not self.text.strip():
            raise ValueError("chunk text must not be empty or whitespace-only")
        if self.id != chunk_id(self.document_id, self.start, self.end):
            raise ValueError("id does not match document_id and span")
        return self
