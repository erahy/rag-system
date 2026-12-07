"""Retrieval evaluation datasets: queries judged by the evidence passages they need.

Each query lists short passages (a sentence or a phrase) copied from the corpus, each with a
grade. A retrieved chunk is relevant to a passage when the chunk's text contains it, compared
after casefolding and collapsing whitespace. Judging by passage text instead of by chunk id keeps
a dataset valid across machines (chunk ids include the source path) and across chunking settings,
which is what lets one dataset compare chunkers. Keep passages shorter than the smallest chunk
size under test: a passage split across two chunks is found in neither.

File format: JSON Lines, one :class:`EvalQuery` per line::

    {"id": "q1", "query": "How do I install on macOS?",
     "passages": [{"text": "Install Python with Homebrew", "grade": 2}]}
"""

import re
import unicodedata
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from rag_system.models import Chunk

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_WHITESPACE = re.compile(r"\s+")


def normalize_for_match(text: str) -> str:
    """NFKC, casefold and collapse whitespace, so layout differences do not hide a match."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


class EvidencePassage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: NonEmpty
    grade: int = Field(default=1, ge=1, le=3, description="1 relevant, 2 important, 3 essential")


class EvalQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: NonEmpty
    query: NonEmpty
    passages: tuple[EvidencePassage, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _distinct_passages(self) -> Self:
        normalized = [normalize_for_match(passage.text) for passage in self.passages]
        if len(set(normalized)) != len(normalized):
            raise ValueError("passages must be distinct (after normalization)")
        return self

    @property
    def grades(self) -> dict[str, int]:
        """Grade per passage, keyed by normalized passage text."""
        return {normalize_for_match(p.text): p.grade for p in self.passages}

    def targets_in(self, chunk: Chunk) -> frozenset[str]:
        """The (normalized) passages this chunk contains."""
        text = normalize_for_match(chunk.text)
        return frozenset(passage for passage in self.grades if passage in text)


class DatasetError(ValueError):
    """An evaluation dataset file could not be read or is invalid."""


def load_dataset(path: Path) -> list[EvalQuery]:
    """Read a JSONL dataset; blank lines are skipped, query ids must be unique.

    Raises:
        DatasetError: unreadable file, invalid line (with its line number) or duplicate id.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise DatasetError(f"cannot read {path}: {error}") from error
    queries: list[EvalQuery] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            query = EvalQuery.model_validate_json(line)
        except ValidationError as error:
            raise DatasetError(f"{path}:{number}: {error}") from error
        if query.id in seen:
            raise DatasetError(f"{path}:{number}: duplicate query id '{query.id}'")
        seen.add(query.id)
        queries.append(query)
    if not queries:
        raise DatasetError(f"{path} contains no queries")
    return queries
