"""The ``index`` command and the pgvector backend of ``ask`` and ``serve``.

Tests marked ``database`` need ``PGVECTOR_TEST_DSN`` (``docker compose up -d --wait`` starts the
database on 127.0.0.1:5442; CI runs one as a service) and are skipped without it. Each uses its own
collection and drops it afterwards.
"""

import io
import os
import shutil
import socket
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest
from psycopg import sql

from rag_system.cli import EXIT_NO_STORE, EXIT_OK, EXIT_USAGE, main
from rag_system.config import EmbeddingProvider, EmbeddingSettings, Settings
from rag_system.embeddings import build_embedder
from rag_system.generation import ScriptedChatModel
from rag_system.storage import EmbeddingMismatchError, build_store
from rag_system.storage.pgvector import PgVectorStore
from tests.test_cli_serve import environment_without_rag_settings, serving

DSN = os.environ.get("PGVECTOR_TEST_DSN")
database = pytest.mark.skipif(not DSN, reason="PGVECTOR_TEST_DSN is not set")

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"
CHUNKING = ("--strategy", "markdown", "--chunk-size", "300", "--chunk-overlap", "50")
QUESTION = "What happens to a job when its worker process dies mid-task?"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


def use_pgvector(monkeypatch: pytest.MonkeyPatch, url: str, collection: str = "default") -> None:
    monkeypatch.setenv("RAG_STORAGE__BACKEND", "pgvector")
    monkeypatch.setenv("RAG_STORAGE__DATABASE_URL", url)
    monkeypatch.setenv("RAG_STORAGE__COLLECTION", collection)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    return Path(shutil.copytree(CORPUS, tmp_path / "corpus"))


# --- without a database -----------------------------------------------------------------------


def test_index_needs_the_pgvector_backend() -> None:
    code, out, err = run("index", str(CORPUS))
    assert (code, out) == (EXIT_USAGE, "")
    assert "RAG_STORAGE__BACKEND=pgvector" in err


def test_pgvector_without_a_url_is_invalid_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_STORAGE__BACKEND", "pgvector")
    code, _, err = run("index", str(CORPUS))
    assert code == EXIT_USAGE
    assert "invalid settings" in err
    assert "RAG_STORAGE__DATABASE_URL" in err


def test_index_of_a_missing_corpus(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_pgvector(monkeypatch, "postgresql://localhost/rag")
    code, _, err = run("index", str(tmp_path / "missing"))
    assert code == EXIT_USAGE
    assert "is not a directory" in err


@pytest.mark.parametrize(
    "argv",
    [
        ("index", str(CORPUS)),
        ("serve", str(CORPUS), "--retriever", "dense"),
        ("ask", str(CORPUS), QUESTION, "--retriever", "hybrid"),
    ],
)
def test_unreachable_database_exits_2_without_the_password(
    monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]
) -> None:
    use_pgvector(monkeypatch, f"postgresql://rag:pw-secret@127.0.0.1:{closed_port()}/rag")
    monkeypatch.setattr("rag_system.cli.build_chat_model", lambda _: ScriptedChatModel([]))
    code, out, err = run(*argv)
    assert (code, out) == (EXIT_NO_STORE, "")
    assert "could not reach the vector database" in err
    assert "pw-secret" not in err


def test_bm25_does_not_open_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    use_pgvector(monkeypatch, f"postgresql://rag:rag@127.0.0.1:{closed_port()}/rag")
    monkeypatch.setattr(
        "rag_system.cli.build_chat_model", lambda _: ScriptedChatModel(["Ready again [1]."])
    )
    code, out, err = run("ask", str(CORPUS), QUESTION, "--retriever", "bm25")
    assert code == EXIT_OK, err
    assert "retriever: bm25" in out


def test_evaluate_notes_that_it_ignores_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    use_pgvector(monkeypatch, f"postgresql://rag:rag@127.0.0.1:{closed_port()}/rag")
    dataset = CORPUS.parent / "queries.jsonl"
    code, _, err = run("evaluate", str(CORPUS), str(dataset), "--retriever", "bm25")
    assert code == EXIT_OK, err
    assert "evaluate always uses the exact in-memory store" in err


# --- against the database ---------------------------------------------------------------------


@pytest.fixture
def collection(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A fresh collection selected through RAG_STORAGE__*, dropped after the test."""
    assert DSN is not None
    name = f"test_{uuid.uuid4().hex[:12]}"
    use_pgvector(monkeypatch, DSN, name)
    yield name
    with psycopg.connect(DSN, autocommit=True) as conn:
        table = sql.Identifier(f"rag_chunks_{name}")
        conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
        conn.execute("DELETE FROM rag_collections WHERE name = %s", (name,))


def row_versions(collection: str) -> list[tuple[str, str]]:
    """(chunk id, row version) of every stored chunk; an upsert would change the version."""
    assert DSN is not None
    table = sql.Identifier(f"rag_chunks_{collection}")
    with psycopg.connect(DSN) as conn:
        rows = conn.execute(
            sql.SQL("SELECT id, xmin::text FROM {} ORDER BY id").format(table)
        ).fetchall()
    return [(str(row[0]), str(row[1])) for row in rows]


@database
def test_index_then_rerun_skips_every_chunk(corpus: Path, collection: str) -> None:
    code, out, err = run("index", str(corpus), *CHUNKING)
    assert code == EXIT_OK, err
    header, counts = out.splitlines()
    assert header.startswith(f"collection {collection}: hashing-blake2b-256, markdown 300/50;")
    assert header.endswith("7 documents, 46 chunks")
    assert counts == "added 46, already stored 0, removed 0"
    versions = row_versions(collection)
    assert len(versions) == 46

    code, out, err = run("index", str(corpus), *CHUNKING)

    assert code == EXIT_OK, err
    assert out.splitlines()[1] == "added 0, already stored 46, removed 0"
    assert row_versions(collection) == versions


@database
def test_reindex_after_a_file_changed(corpus: Path, collection: str) -> None:
    assert run("index", str(corpus), *CHUNKING)[0] == EXIT_OK
    (corpus / "overview.md").write_text("# Overview\n\nRewritten.\n", encoding="utf-8")

    code, _, err = run("serve", str(corpus), "--retriever", "dense", *CHUNKING)
    assert code == EXIT_NO_STORE
    assert "out of date with the corpus" in err
    assert f"python -m rag_system index {corpus}" in err

    code, out, err = run("index", str(corpus), *CHUNKING)
    assert code == EXIT_OK, err
    added, skipped, removed = (int(part.split()[-1]) for part in out.splitlines()[1].split(", "))
    assert added == 1
    assert removed > 0
    assert added + skipped == len(row_versions(collection))


@database
def test_ask_answers_from_the_stored_collection(
    corpus: Path, collection: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run("index", str(corpus), *CHUNKING)[0] == EXIT_OK
    versions = row_versions(collection)
    model = ScriptedChatModel(["The job becomes ready again [1]."])
    monkeypatch.setattr("rag_system.cli.build_chat_model", lambda _: model)

    code, out, err = run("ask", str(corpus), QUESTION, "--retriever", "hybrid", *CHUNKING)

    assert code == EXIT_OK, err
    assert "retriever: rrf:k=60,depth=50[dense:hashing-blake2b-256" in out
    assert "[1] " in out
    assert row_versions(collection) == versions


@database
@pytest.mark.parametrize(
    ("setting", "value", "message"),
    [
        ("chunking", "--chunk-size=400", "was built with chunking"),
        ("embedder", "128", "holds hashing-blake2b-256 (256 dims)"),
    ],
)
def test_other_settings_than_the_collection_was_built_with_are_refused(
    corpus: Path,
    collection: str,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    value: str,
    message: str,
) -> None:
    assert run("index", str(corpus), *CHUNKING)[0] == EXIT_OK
    versions = row_versions(collection)
    argv = ["index", str(corpus), *CHUNKING]
    if setting == "chunking":
        argv.append(value)
    else:
        monkeypatch.setenv("RAG_EMBEDDINGS__DIMENSIONS", value)

    for command in (argv, ["serve", *argv[1:], "--retriever", "dense"]):
        code, out, err = run(*command)
        assert (code, out) == (EXIT_NO_STORE, ""), err
        assert message in err
        assert "RAG_STORAGE__COLLECTION" in err
    assert row_versions(collection) == versions


@database
def test_a_collection_is_bound_to_the_embedding_prefixes(collection: str) -> None:
    settings = Settings(_env_file=None).storage
    plain = EmbeddingSettings(provider=EmbeddingProvider.OPENAI_COMPATIBLE, model="m", dimensions=3)
    prefixed = plain.model_copy(update={"document_prefix": "passage: "})
    first = build_store(settings, build_embedder(prefixed))
    assert isinstance(first, PgVectorStore)
    first.close()

    with pytest.raises(EmbeddingMismatchError, match="document='passage: '"):
        build_store(settings, build_embedder(plain))
    reopened = build_store(settings, build_embedder(prefixed))
    assert isinstance(reopened, PgVectorStore)
    reopened.close()


@database
def test_served_process_keeps_its_index_across_a_restart(
    corpus: Path, collection: str, tmp_path: Path
) -> None:
    assert DSN is not None
    assert run("index", str(corpus), *CHUNKING)[0] == EXIT_OK
    versions = row_versions(collection)
    env = environment_without_rag_settings(
        RAG_STORAGE__BACKEND="pgvector",
        RAG_STORAGE__DATABASE_URL=DSN,
        RAG_STORAGE__COLLECTION=collection,
    )
    argv = (str(corpus), "--retriever", "dense", *CHUNKING)
    query = {"query": "worker lease expired", "top_k": 5}

    results = []
    for run_number in (1, 2):
        log_path = tmp_path / f"serve-{run_number}.log"
        with serving(*argv, cwd=tmp_path, log_path=log_path, env=env) as client:
            health = client.get("/health").json()
            search = client.post("/search", json=query)
        assert search.status_code == 200, log_path.read_text(encoding="utf-8")
        assert health["documents"] == 7
        results.append([hit["chunk_id"] for hit in search.json()["hits"]])

    assert len(results[0]) == 5
    assert results[0] == results[1]
    assert row_versions(collection) == versions


@database
def test_served_process_answers_concurrent_searches_from_its_pool(
    corpus: Path, collection: str, tmp_path: Path
) -> None:
    assert DSN is not None
    assert run("index", str(corpus), *CHUNKING)[0] == EXIT_OK
    env = environment_without_rag_settings(
        RAG_STORAGE__BACKEND="pgvector",
        RAG_STORAGE__DATABASE_URL=DSN,
        RAG_STORAGE__COLLECTION=collection,
        RAG_STORAGE__POOL_SIZE="3",
    )
    queries = [
        {"query": text, "top_k": 3}
        for text in ("worker lease expired", "retry backoff", "dead letter queue", QUESTION)
    ]
    log_path = tmp_path / "serve.log"
    with serving(
        str(corpus), "--retriever", "dense", *CHUNKING, cwd=tmp_path, log_path=log_path, env=env
    ) as client:
        expected = [client.post("/search", json=query).json()["hits"] for query in queries]
        with ThreadPoolExecutor(8) as pool:
            responses = list(
                pool.map(lambda query: client.post("/search", json=query), queries * 4)
            )

    assert [response.status_code for response in responses] == [200] * 16, log_path.read_text(
        encoding="utf-8"
    )
    assert [response.json()["hits"] for response in responses] == expected * 4
