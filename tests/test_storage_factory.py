"""``build_store`` and the id/delete part of the store contract, without a database."""

import socket
import sys

import pytest
from pydantic import SecretStr

from rag_system.config import (
    ChunkingSettings,
    EmbeddingProvider,
    EmbeddingSettings,
    StorageBackend,
    StorageSettings,
)
from rag_system.embeddings import HashingEmbedder, build_embedder
from rag_system.models import Chunk, Document
from rag_system.retrieval import DenseRetriever
from rag_system.storage import (
    EmbeddingMismatchError,
    InMemoryVectorStore,
    StorageError,
    StorageUnavailableError,
    build_store,
)
from rag_system.storage.factory import chunking_signature


def closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


def pgvector_settings(url: str) -> StorageSettings:
    return StorageSettings(backend=StorageBackend.PGVECTOR, database_url=SecretStr(url))


def test_memory_backend_builds_an_empty_store_bound_to_the_embedder() -> None:
    store = build_store(StorageSettings(), HashingEmbedder(64))
    assert isinstance(store, InMemoryVectorStore)
    assert (store.model_name, store.dimensions, len(store)) == ("hashing-blake2b-64", 64, 0)


def test_unreachable_database_is_a_storage_unavailable_error() -> None:
    settings = pgvector_settings(f"postgresql://rag:pw-secret@127.0.0.1:{closed_port()}/rag")
    with pytest.raises(StorageUnavailableError, match="cannot connect") as caught:
        build_store(settings, HashingEmbedder(8))
    assert "pw-secret" not in str(caught.value)


def test_pgvector_backend_without_psycopg_says_which_extra_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rag_system.storage.pgvector", None)
    with pytest.raises(StorageError, match=r"'pgvector' extra"):
        build_store(pgvector_settings("postgresql://localhost/rag"), HashingEmbedder(8))


def test_chunking_signature_is_canonical_json() -> None:
    signature = chunking_signature(ChunkingSettings(chunk_size=300, chunk_overlap=50))
    assert signature == '{"chunk_overlap": 50, "chunk_size": 300, "strategy": "recursive"}'


def test_memory_store_lists_and_deletes_chunks_by_id() -> None:
    document = Document.create(source="d.txt", media_type="text/plain", text="alpha beta")
    first = Chunk.from_span(document, index=0, start=0, end=5)
    second = Chunk.from_span(document, index=1, start=6, end=10)
    store = InMemoryVectorStore(model_name="m", dimensions=2)
    store.add([first, second], [[1, 0], [0, 1]])

    assert store.chunk_ids() == {first.id, second.id}
    assert store.delete([first.id, "not-stored"]) == 1
    assert store.chunk_ids() == {second.id}
    assert [hit.chunk for hit in store.search([1, 0.5], k=5)] == [second]
    assert store.delete([]) == 0


@pytest.mark.parametrize(
    ("pool_size", "pool_timeout", "message"),
    [(0, 30.0, "pool_size"), (5, 0.0, "pool_timeout")],
)
def test_pool_arguments_are_checked_before_connecting(
    pool_size: int, pool_timeout: float, message: str
) -> None:
    from rag_system.storage.pgvector import PgVectorStore

    with pytest.raises(ValueError, match=message):
        PgVectorStore(
            f"postgresql://rag@127.0.0.1:{closed_port()}/rag",
            model_name="m",
            dimensions=3,
            pool_size=pool_size,
            pool_timeout=pool_timeout,
        )


def test_vectors_made_with_other_prefixes_are_refused() -> None:
    plain = EmbeddingSettings(provider=EmbeddingProvider.OPENAI_COMPATIBLE, model="m", dimensions=3)
    prefixed = plain.model_copy(update={"document_prefix": "passage: "})
    store = build_store(StorageSettings(), build_embedder(plain))

    with pytest.raises(EmbeddingMismatchError, match="document='passage: '"):
        DenseRetriever(build_embedder(prefixed), store)
