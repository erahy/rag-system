"""Deterministic feature-hashing embedder.

This is a baseline and test embedder, not a semantic model: two texts are close only if
they share words. It needs no network or model download and returns the same vector for
the same text in every process and on every machine (it uses BLAKE2b, not Python's
salted ``hash()``).
"""

import hashlib
import math
import re
import unicodedata
from collections.abc import Sequence

from rag_system.embeddings.base import Vector, validate_texts

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """NFKC-normalize, casefold and split into word tokens (letters, digits, underscore)."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


class HashingEmbedder:
    """Signed feature hashing of word counts into an L2-normalized vector.

    Each token is hashed to a bucket and a sign; the sign halves the bias that bucket
    collisions would otherwise add. Text without any word token maps to the zero vector.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self._dimensions = dimensions

    @property
    def model_name(self) -> str:
        return f"hashing-blake2b-{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        validate_texts(texts)
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        return self.embed_documents([text])[0]

    def _embed(self, text: str) -> Vector:
        vector = [0.0] * self._dimensions
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            sign = 1.0 if value & 1 else -1.0
            vector[(value >> 1) % self._dimensions] += sign
        norm = math.sqrt(sum(component * component for component in vector))
        if norm == 0.0:
            return vector
        return [component / norm for component in vector]
