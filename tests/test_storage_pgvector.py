"""PgVectorStore against a real PostgreSQL with pgvector.

Skipped unless ``PGVECTOR_TEST_DSN`` names a database (``docker compose up -d --wait`` starts one
on 127.0.0.1:5442; CI runs one as a service). Every test works in its own collection and drops it.
"""

import os
import threading
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from rag_system.chunking import build_chunker
from rag_system.embeddings import HashingEmbedder
from rag_system.evaluation import load_dataset, load_records
from rag_system.ingestion import ingest_directory
from rag_system.models import Chunk, Document
from rag_system.retrieval import DenseRetriever
from rag_system.storage import ChunkingMismatchError, EmbeddingMismatchError, InMemoryVectorStore
from rag_system.storage.pgvector import PgVectorStore, StorageUnavailableError

DSN = os.environ.get("PGVECTOR_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="PGVECTOR_TEST_DSN is not set")

V2 = Path(__file__).parent.parent / "benchmarks" / "driftwood" / "v2"


def chunks_of(*texts: str, source: str = "doc.txt", **metadata: str | int | bool) -> list[Chunk]:
    document = Document.create(source=source, media_type="text/plain", text="\n".join(texts))
    chunks: list[Chunk] = []
    start = 0
    for index, text in enumerate(texts):
        chunks.append(
            Chunk.from_span(
                document, index=index, start=start, end=start + len(text), metadata=metadata
            )
        )
        start += len(text) + 1
    return chunks


def collection_name() -> str:
    return f"test_{uuid.uuid4().hex[:12]}"


@pytest.fixture
def stores() -> Iterator[list[PgVectorStore]]:
    """Stores opened by a test; each is dropped and closed afterwards."""
    opened: list[PgVectorStore] = []
    yield opened
    for store in opened:
        store.drop()
        store.close()


def open_store(
    stores: list[PgVectorStore],
    *,
    dimensions: int = 3,
    model_name: str = "test-model",
    collection: str | None = None,
    chunking: str | None = None,
    pool_size: int = 5,
    pool_timeout: float = 30.0,
) -> PgVectorStore:
    assert DSN is not None
    store = PgVectorStore(
        DSN,
        model_name=model_name,
        dimensions=dimensions,
        collection=collection or collection_name(),
        chunking=chunking,
        pool_size=pool_size,
        pool_timeout=pool_timeout,
    )
    stores.append(store)
    return store


def test_returns_nearest_by_cosine_best_first(stores: list[PgVectorStore]) -> None:
    first, second, third = chunks_of("x axis", "y axis", "diagonal")
    store = open_store(stores)
    store.add([first, second, third], [[2, 0, 0], [0, 5, 0], [1, 1, 0]])

    hits = store.search([1, 0.1, 0], k=2)
    assert [hit.chunk for hit in hits] == [first, third]
    assert hits[0].score == pytest.approx(1 / 1.01**0.5, abs=1e-6)
    assert hits[1].score == pytest.approx(1.1 / (2 * 1.01) ** 0.5, abs=1e-6)


def test_chunks_round_trip_with_metadata(stores: list[PgVectorStore]) -> None:
    [chunk] = chunks_of("only", kind="manual", page=3, draft=False)
    store = open_store(stores)
    store.add([chunk], [[1, 0, 0]])

    [hit] = store.search([1, 0, 0], k=1)
    assert hit.chunk == chunk
    assert hit.chunk.metadata == {"kind": "manual", "page": 3, "draft": False}


def test_upsert_by_chunk_id_is_idempotent(stores: list[PgVectorStore]) -> None:
    [chunk] = chunks_of("only")
    store = open_store(stores)
    store.add([chunk], [[1, 0, 0]])
    store.add([chunk], [[0, 1, 0]])

    assert len(store) == 1
    [hit] = store.search([0, 1, 0], k=5)
    assert hit.score == pytest.approx(1.0, abs=1e-6)


def test_ties_are_ordered_like_the_in_memory_store(stores: list[PgVectorStore]) -> None:
    chunks = chunks_of("one", "two", "three", "one", "Zeta", "éclair")
    for order in (chunks, chunks[::-1]):
        store = open_store(stores)
        store.add(order, [[1, 0, 0]] * len(order))
        memory = InMemoryVectorStore(model_name="test-model", dimensions=3)
        memory.add(order, [[1, 0, 0]] * len(order))

        expected = [hit.chunk for hit in memory.search([1, 0, 0], k=10)]
        assert [hit.chunk for hit in store.search([1, 0, 0], k=10)] == expected
        assert [chunk.text for chunk in expected] == [
            "Zeta",
            "one",
            "one",
            "three",
            "two",
            "éclair",
        ]


def test_metadata_and_document_filters(stores: list[PgVectorStore]) -> None:
    manual = chunks_of("install guide", source="a.md", kind="manual")
    notes = chunks_of("install notes", source="b.md", kind="notes")
    store = open_store(stores)
    store.add([*manual, *notes], [[1, 0, 0], [1, 0, 0]])

    assert [h.chunk for h in store.search([1, 0, 0], 5, {"kind": "notes"})] == notes
    by_doc = store.search([1, 0, 0], 5, {"document_id": manual[0].document_id})
    assert [h.chunk for h in by_doc] == manual
    both = {"document_id": manual[0].document_id, "kind": "notes"}
    assert store.search([1, 0, 0], 5, both) == []
    assert store.search([1, 0, 0], 5, {"missing_key": "x"}) == []


def test_a_set_of_document_ids_matches_any_of_them(stores: list[PgVectorStore]) -> None:
    a, b, c = (chunks_of("same text", source=name, kind=name[0]) for name in ("a", "b", "c"))
    store = open_store(stores)
    store.add([*a, *b, *c], [[1, 0, 0]] * 3)

    wanted = frozenset({a[0].document_id, c[0].document_id, "unknown"})
    hits = store.search([1, 0, 0], 5, {"document_id": wanted})
    assert {hit.chunk.document_id for hit in hits} == {a[0].document_id, c[0].document_id}
    both = store.search([1, 0, 0], 5, {"document_id": wanted, "kind": "c"})
    assert [hit.chunk for hit in both] == c
    assert store.search([1, 0, 0], 5, {"document_id": frozenset()}) == []


def test_zero_query_matches_nothing(stores: list[PgVectorStore]) -> None:
    store = open_store(stores)
    store.add(chunks_of("word"), [[1, 0, 0]])
    assert store.search([0, 0, 0], k=3) == []


def test_wrong_sizes_and_arguments_are_refused(stores: list[PgVectorStore]) -> None:
    store = open_store(stores)
    with pytest.raises(EmbeddingMismatchError, match="expects 3"):
        store.add(chunks_of("word"), [[1, 0]])
    with pytest.raises(EmbeddingMismatchError):
        store.search([1, 0], k=1)
    with pytest.raises(ValueError, match="1 chunks but 2 vectors"):
        store.add(chunks_of("word"), [[1, 0, 0], [0, 1, 0]])
    with pytest.raises(ValueError, match="k must be positive"):
        store.search([1, 0, 0], k=0)


def test_a_collection_is_bound_to_its_model(stores: list[PgVectorStore]) -> None:
    store = open_store(stores)
    store.add(chunks_of("word"), [[1, 0, 0]])

    with pytest.raises(EmbeddingMismatchError, match="holds test-model"):
        open_store([], collection=store.collection, dimensions=4)
    with pytest.raises(EmbeddingMismatchError, match="holds test-model"):
        open_store([], collection=store.collection, model_name="other-model")

    again = open_store([], collection=store.collection)
    assert len(again) == 1
    again.close()


def test_chunk_ids_and_delete(stores: list[PgVectorStore]) -> None:
    first, second, third = chunks_of("one", "two", "three")
    store = open_store(stores)
    store.add([first, second, third], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    assert store.chunk_ids() == {first.id, second.id, third.id}
    assert store.delete([first.id, third.id, "not-stored"]) == 2
    assert store.delete([]) == 0
    assert store.chunk_ids() == {second.id}
    assert [hit.chunk for hit in store.search([1, 1, 1], k=5)] == [second]


def test_a_collection_is_bound_to_its_chunking(stores: list[PgVectorStore]) -> None:
    store = open_store(stores, chunking="markdown 300/50")
    store.add(chunks_of("word"), [[1, 0, 0]])

    with pytest.raises(ChunkingMismatchError, match="built with chunking markdown 300/50"):
        open_store([], collection=store.collection, chunking="recursive 1000/150")

    unchecked = open_store([], collection=store.collection)
    assert unchecked.chunking == "markdown 300/50"
    unchecked.close()
    same = open_store([], collection=store.collection, chunking="markdown 300/50")
    assert len(same) == 1
    same.close()


def test_a_collection_without_chunking_records_the_first_one_given(
    stores: list[PgVectorStore],
) -> None:
    store = open_store(stores)
    assert store.chunking is None

    open_store([], collection=store.collection, chunking="fixed 200/0").close()

    with pytest.raises(ChunkingMismatchError):
        open_store([], collection=store.collection, chunking="fixed 300/0")


def test_a_closed_connection_is_a_typed_error(stores: list[PgVectorStore]) -> None:
    store = open_store(stores)
    second = open_store([], collection=store.collection)
    second.close()
    with pytest.raises(StorageUnavailableError, match="unavailable"):
        second.search([1, 0, 0], k=1)
    with pytest.raises(StorageUnavailableError):
        second.chunk_ids()


@pytest.mark.parametrize("name", ["", "Upper", "1abc", "a-b", "x" * 41, "a; drop table x"])
def test_invalid_collection_names_are_refused(name: str) -> None:
    assert DSN is not None
    with pytest.raises(ValueError, match="invalid collection name"):
        PgVectorStore(DSN, model_name="m", dimensions=3, collection=name)


def test_unreachable_database_is_a_typed_error() -> None:
    with pytest.raises(StorageUnavailableError, match="cannot connect"):
        PgVectorStore(
            "postgresql://nobody:nothing@127.0.0.1:1/none?connect_timeout=2",
            model_name="m",
            dimensions=3,
        )


def test_driftwood_rankings_match_the_exact_store_up_to_near_ties(
    stores: list[PgVectorStore],
) -> None:
    """Every Driftwood v2 query (markdown 300/50, hashing embedder) through both stores.

    pgvector keeps single-precision floats, so scores that tie exactly in the in-memory store can
    differ by ~1e-8 there and lose the text tie-break. Each pgvector hit must therefore be one of
    the in-memory hits whose score is within ``tolerance`` (1e-6) of the in-memory hit at that rank.
    """
    tolerance = 1e-6
    embedder = HashingEmbedder(dimensions=256)
    [recorded] = [
        record
        for record in load_records(V2 / "results.jsonl")
        if record.retriever.startswith("dense:")
        and record.chunking.chunk_size == 300
        and record.reranking is None
    ]
    chunker = build_chunker(recorded.chunking)
    chunks = [
        chunk
        for document in ingest_directory(V2 / "corpus").documents
        for chunk in chunker.chunk(document)
    ]
    memory = DenseRetriever(
        embedder, InMemoryVectorStore(model_name=embedder.model_name, dimensions=256)
    )
    memory.index(chunks)
    store = open_store(stores, model_name=embedder.model_name, dimensions=256)
    database = DenseRetriever(embedder, store)
    database.index(chunks)
    assert len(store) == len(chunks)

    swapped = compared = 0
    for query in load_dataset(V2 / "queries.jsonl"):
        exact = memory.retrieve(query.query, 30)
        found = database.retrieve(query.query, 10)
        assert len(found) == min(10, len(exact))
        for rank, hit in enumerate(found):
            assert hit.score == pytest.approx(exact[rank].score, abs=tolerance), query.id
            near = {
                other.chunk.id
                for other in exact
                if abs(other.score - exact[rank].score) <= tolerance
            }
            assert hit.chunk.id in near, (query.id, rank)
            swapped += hit.chunk.id != exact[rank].chunk.id
            compared += 1
    # Measured 2026-12-17 (pgvector 0.8.1): 6 of 640 positions hold another member of a near-tie.
    assert swapped <= compared * 0.02


def test_overlapping_calls_get_connections_of_their_own(stores: list[PgVectorStore]) -> None:
    """Three threads hold a pooled connection at the same time: with one shared connection, as
    before the pool, the barrier would time out."""
    store = open_store(stores, pool_size=3)
    barrier = threading.Barrier(3, timeout=10)

    def backend_while_all_hold_one(_: int) -> int:
        with store._connection() as conn:
            row = conn.execute("SELECT pg_backend_pid()").fetchone()
            barrier.wait()
        assert row is not None
        return int(row[0])

    with ThreadPoolExecutor(3) as pool:
        backends = set(pool.map(backend_while_all_hold_one, range(3)))
    assert len(backends) == 3
    assert store.pool_size == 3


def test_a_call_that_finds_every_connection_busy_is_unavailable(
    stores: list[PgVectorStore],
) -> None:
    store = open_store(stores, pool_size=1, pool_timeout=0.5)
    with (
        store._connection(),
        pytest.raises(StorageUnavailableError, match="couldn't get a connection"),
    ):
        store.search([1, 0, 0], k=1)
    assert store.search([1, 0, 0], k=1) == []


def test_searches_from_many_threads_match_one_thread(stores: list[PgVectorStore]) -> None:
    chunks = chunks_of("north", "east", "south", "west", "up")
    store = open_store(stores, pool_size=4)
    store.add(chunks, [[0, 1, 0], [1, 0, 0], [0, -1, 0], [-1, 0, 0], [0, 0, 1]])
    queries = [[1.0, 0.2 * i, 0.1] for i in range(-5, 6)]
    expected = [store.search(query, k=3) for query in queries]

    with ThreadPoolExecutor(8) as pool:
        for _ in range(3):
            assert list(pool.map(lambda query: store.search(query, k=3), queries)) == expected
