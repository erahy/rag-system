"""The ``collections`` command: list the pgvector collections and drop one after confirmation.

Tests marked ``database`` need ``PGVECTOR_TEST_DSN`` (``docker compose up -d --wait`` starts the
database on 127.0.0.1:5442; CI runs one as a service) and are skipped without it. The database is
shared with other tests, so listings are checked for this test's collections only.
"""

import uuid
from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql

from rag_system.cli import EXIT_NO_STORE, EXIT_OK, EXIT_USAGE
from rag_system.config import ChunkingSettings, ChunkingStrategy
from rag_system.storage.factory import chunking_signature
from rag_system.storage.pgvector import PgVectorStore, drop_collection, list_collections
from tests.test_cli_index import DSN, closed_port, database, run, use_pgvector
from tests.test_storage_pgvector import chunks_of

MARKDOWN_300_50 = ChunkingSettings(
    strategy=ChunkingStrategy.MARKDOWN, chunk_size=300, chunk_overlap=50
)

# --- without a database -----------------------------------------------------------------------


def test_collections_need_the_pgvector_backend() -> None:
    code, out, err = run("collections")
    assert (code, out) == (EXIT_USAGE, "")
    assert "RAG_STORAGE__BACKEND=pgvector" in err


def test_yes_without_drop_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    use_pgvector(monkeypatch, f"postgresql://rag:rag@127.0.0.1:{closed_port()}/rag")
    code, out, err = run("collections", "--yes")
    assert (code, out) == (EXIT_USAGE, "")
    assert "--yes confirms --drop NAME" in err


def test_an_invalid_name_is_refused_before_connecting(monkeypatch: pytest.MonkeyPatch) -> None:
    use_pgvector(monkeypatch, f"postgresql://rag:rag@127.0.0.1:{closed_port()}/rag")
    code, out, err = run("collections", "--drop", "Robert'); DROP TABLE x;--", "--yes")
    assert (code, out) == (EXIT_USAGE, "")
    assert "invalid collection name" in err


@pytest.mark.parametrize("argv", [(), ("--drop", "old"), ("--drop", "old", "--yes")])
def test_unreachable_database_exits_2_without_the_password(
    monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]
) -> None:
    use_pgvector(monkeypatch, f"postgresql://rag:pw-secret@127.0.0.1:{closed_port()}/rag")
    code, out, err = run("collections", *argv)
    assert (code, out) == (EXIT_NO_STORE, "")
    assert "could not reach the vector database" in err
    assert "pw-secret" not in err


# --- against the database ---------------------------------------------------------------------


@pytest.fixture
def names(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Fresh collection names; whatever exists under them afterwards is removed."""
    assert DSN is not None
    use_pgvector(monkeypatch, DSN, "unused_by_these_tests")
    created: list[str] = []
    yield created
    with psycopg.connect(DSN, autocommit=True) as conn:
        for name in created:
            table = sql.Identifier(f"rag_chunks_{name}")
            conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
            conn.execute("DELETE FROM rag_collections WHERE name = %s", (name,))


def create(names: list[str], *texts: str, chunking: ChunkingSettings | None = None) -> str:
    """A collection holding one chunk per text, with 3-dimensional vectors."""
    assert DSN is not None
    name = f"test_{uuid.uuid4().hex[:12]}"
    names.append(name)
    signature = None if chunking is None else chunking_signature(chunking)
    with PgVectorStore(
        DSN, model_name="test-model", dimensions=3, collection=name, chunking=signature
    ) as store:
        if texts:
            chunks = chunks_of(*texts)
            store.add(chunks, [[1.0, float(index), 0.0] for index in range(len(chunks))])
    return name


def line_of(out: str, name: str) -> str:
    return next(line for line in out.splitlines() if f" {name} " in f"{line} ")


def words(line: str) -> str:
    return " ".join(line.split())


@database
def test_list_shows_chunks_model_and_chunking(
    monkeypatch: pytest.MonkeyPatch, names: list[str]
) -> None:
    built = create(names, "alpha", "beta", chunking=MARKDOWN_300_50)
    unrecorded = create(names)
    assert DSN is not None
    use_pgvector(monkeypatch, DSN, built)

    code, out, err = run("collections")

    assert (code, err) == (EXIT_OK, "")
    assert out.splitlines()[0].split() == ["collection", "chunks", "embedding", "model", "chunking"]
    assert words(line_of(out, built)) == f"* {built} 2 test-model (3 dims) markdown 300/50"
    assert words(line_of(out, unrecorded)) == f"{unrecorded} 0 test-model (3 dims) not recorded"


@database
def test_drop_without_yes_only_says_what_it_would_delete(names: list[str]) -> None:
    name = create(names, "alpha", "beta", "gamma")

    code, out, err = run("collections", "--drop", name)

    assert (code, out) == (EXIT_USAGE, "")
    assert f"would drop collection {name} (3 chunks, test-model)" in err
    assert "--yes" in err
    assert DSN is not None
    assert name in {info.name for info in list_collections(DSN)}


@database
def test_drop_with_yes_deletes_the_table_and_registration(names: list[str]) -> None:
    name = create(names, "alpha")

    code, out, err = run("collections", "--drop", name, "--yes")

    assert (code, err) == (EXIT_OK, "")
    assert out == f"dropped collection {name} (1 chunk)\n"
    assert DSN is not None
    assert name not in {info.name for info in list_collections(DSN)}
    with psycopg.connect(DSN) as conn:
        row = conn.execute("SELECT to_regclass(%s)", (f"rag_chunks_{name}",)).fetchone()
    assert row == (None,)


@database
@pytest.mark.parametrize("confirmed", [False, True])
def test_dropping_a_missing_collection_is_an_error(names: list[str], confirmed: bool) -> None:
    name = f"test_{uuid.uuid4().hex[:12]}"
    code, out, err = run("collections", "--drop", name, *(["--yes"] if confirmed else []))
    assert (code, out) == (EXIT_USAGE, "")
    assert f"there is no collection {name!r}" in err


@database
def test_a_registration_without_a_table_is_listed_and_dropped(names: list[str]) -> None:
    name = create(names, "alpha")
    assert DSN is not None
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP TABLE {}").format(sql.Identifier(f"rag_chunks_{name}")))

    (info,) = [info for info in list_collections(DSN) if info.name == name]
    assert info.chunks is None
    code, out, _ = run("collections")
    assert code == EXIT_OK
    assert line_of(out, name).split()[1:3] == ["no", "table"]

    assert drop_collection(DSN, name) == 0
    assert drop_collection(DSN, name) is None
    assert name not in {info.name for info in list_collections(DSN)}


@database
def test_a_dropped_collection_can_be_built_again(names: list[str]) -> None:
    name = create(names, "alpha", chunking=MARKDOWN_300_50)
    assert DSN is not None
    assert drop_collection(DSN, name) == 1
    with PgVectorStore(
        DSN, model_name="other-model", dimensions=4, collection=name, chunking=None
    ) as store:
        assert len(store) == 0
    (info,) = [info for info in list_collections(DSN) if info.name == name]
    assert (info.model_name, info.dimensions, info.chunking, info.chunks) == (
        "other-model",
        4,
        None,
        0,
    )
