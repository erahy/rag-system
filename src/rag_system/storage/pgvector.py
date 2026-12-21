"""PostgreSQL + pgvector store with exact cosine search (ADR 0012).

Each collection is one table, ``rag_chunks_<collection>``, bound to one embedding model and
dimension through a row in ``rag_collections``; opening a collection with another model or size
raises :class:`EmbeddingMismatchError`. A collection opened with a chunking description records
it, and opening it later with another one raises :class:`ChunkingMismatchError`. Vectors are
stored L2-normalized, as in the in-memory store, so the inner product is the cosine similarity.
There is no approximate index: every query scans the collection, so results match
:class:`InMemoryVectorStore` up to pgvector's single precision, and the tie order is the one
:func:`ranking_key` defines (text compared byte-wise with ``COLLATE "C"``, which for UTF-8 is
code-point order, as in Python).
"""

import json
import math
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, Self, cast

import psycopg
from psycopg import sql

from rag_system.config import check_collection_name
from rag_system.embeddings.base import Vector
from rag_system.models import Chunk, Metadata
from rag_system.storage.base import (
    DOCUMENT_ID_KEY,
    ChunkingMismatchError,
    EmbeddingMismatchError,
    MetadataFilter,
    SearchHit,
    StorageError,
    StorageUnavailableError,
)

__all__ = [
    "MAX_DIMENSIONS",
    "CollectionInfo",
    "PgVectorStore",
    "StorageUnavailableError",
    "drop_collection",
    "list_collections",
]

MAX_DIMENSIONS: Final = 16000
"""pgvector's limit for the ``vector`` type."""
CONNECT_TIMEOUT_SECONDS: Final = 10
_SETUP_LOCK: Final = "SELECT pg_advisory_xact_lock(hashtext('rag_system_setup'))"


@dataclass(frozen=True, slots=True)
class CollectionInfo:
    """One registered collection, as :func:`list_collections` reports it."""

    name: str
    model_name: str
    dimensions: int
    chunking: str | None
    """The recorded chunking description, ``None`` if the collection never recorded one."""
    chunks: int | None
    """Stored chunks; ``None`` when the registration has no table (a half-dropped collection)."""


class PgVectorStore:
    """A :class:`~rag_system.storage.base.VectorStore` in PostgreSQL with the pgvector extension.

    Holds one connection; close it with :meth:`close` or use the store as a context manager.
    """

    def __init__(
        self,
        conninfo: str,
        *,
        model_name: str,
        dimensions: int,
        collection: str = "default",
        chunking: str | None = None,
    ) -> None:
        """Connect, create the extension and tables if needed, and check the collection's model.

        ``chunking`` describes how the stored chunks were cut (any string; the factory passes the
        chunking settings as JSON). A collection without one records it; ``None`` skips the check.

        Raises:
            ValueError: empty model name, dimensions out of range, or an invalid collection name.
            StorageUnavailableError: the database cannot be reached.
            EmbeddingMismatchError: the collection exists for another model or dimension.
            ChunkingMismatchError: the collection was built with another ``chunking``.
        """
        if not model_name.strip():
            raise ValueError("model_name must not be empty")
        if not 1 <= dimensions <= MAX_DIMENSIONS:
            raise ValueError(f"dimensions must be between 1 and {MAX_DIMENSIONS}, got {dimensions}")
        check_collection_name(collection)
        self._model_name = model_name
        self._dimensions = dimensions
        self._collection = collection
        self._chunking = chunking
        self._table = sql.Identifier(f"rag_chunks_{collection}")
        try:
            self._conn = psycopg.connect(
                conninfo, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS
            )
        except psycopg.OperationalError as error:
            raise StorageUnavailableError(f"cannot connect to PostgreSQL: {error}") from error
        try:
            with _reachable():
                self._set_up()
        except BaseException:
            self._conn.close()
            raise

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def collection(self) -> str:
        return self._collection

    @property
    def chunking(self) -> str | None:
        """The chunking the collection was built with, if it recorded one."""
        return self._chunking

    def __len__(self) -> int:
        with _reachable():
            statement = sql.SQL("SELECT count(*) FROM {}").format(self._table)
            row = self._conn.execute(statement).fetchone()
        return int(row[0]) if row else 0

    def chunk_ids(self) -> set[str]:
        """Ids of every stored chunk."""
        with _reachable():
            rows = self._conn.execute(sql.SQL("SELECT id FROM {}").format(self._table)).fetchall()
        return {str(row[0]) for row in rows}

    def delete(self, ids: Collection[str]) -> int:
        """Remove the chunks with these ids; returns how many were stored."""
        if not ids:
            return 0
        statement = sql.SQL("DELETE FROM {} WHERE id = ANY(%s)").format(self._table)
        with _reachable():
            cursor = self._conn.execute(statement, (list(ids),))
        return cursor.rowcount

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        """Upsert chunks with their vectors (stored L2-normalized), in one transaction.

        Raises:
            ValueError: ``chunks`` and ``vectors`` differ in length.
            EmbeddingMismatchError: a vector has the wrong number of dimensions.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        rows = [
            (
                chunk.id,
                chunk.document_id,
                chunk.index,
                chunk.text,
                chunk.start,
                chunk.end,
                json.dumps(chunk.metadata),
                _literal(self._normalize(vector)),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        statement = sql.SQL(
            "INSERT INTO {} (id, document_id, chunk_index, text, start_offset, end_offset, "
            "metadata, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector) "
            "ON CONFLICT (id) DO UPDATE SET document_id = EXCLUDED.document_id, "
            "chunk_index = EXCLUDED.chunk_index, text = EXCLUDED.text, "
            "start_offset = EXCLUDED.start_offset, end_offset = EXCLUDED.end_offset, "
            "metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding"
        ).format(self._table)
        with _reachable(), self._conn.transaction(), self._conn.cursor() as cursor:
            cursor.executemany(statement, rows)

    def search(self, query: Vector, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        """The ``k`` chunks most similar to ``query`` (cosine), best first.

        ``where`` keys other than ``document_id`` match with jsonb containment, so a boolean and a
        number never match each other (in memory, ``True == 1``). A zero query vector matches
        nothing.
        """
        if k < 1:
            raise ValueError(f"k must be positive, got {k}")
        unit_query = self._normalize(query)
        if not any(unit_query):
            return []
        conditions: list[sql.Composable] = []
        parameters: list[Any] = [_literal(unit_query)]
        metadata = {key: value for key, value in (where or {}).items() if key != DOCUMENT_ID_KEY}
        if metadata:
            conditions.append(sql.SQL("metadata @> %s::jsonb"))
            parameters.append(json.dumps(metadata))
        if where and DOCUMENT_ID_KEY in where:
            wanted = where[DOCUMENT_ID_KEY]
            if isinstance(wanted, frozenset):
                conditions.append(sql.SQL("document_id = ANY(%s)"))
                parameters.append(sorted(wanted))
            else:
                conditions.append(sql.SQL("document_id = %s"))
                parameters.append(wanted)
        filter_clause = (
            sql.SQL("WHERE ") + sql.SQL(" AND ").join(conditions) if conditions else sql.SQL("")
        )
        statement = sql.SQL(
            "SELECT id, document_id, chunk_index, text, start_offset, end_offset, metadata, "
            "-(embedding <#> q.v) AS score FROM {} CROSS JOIN (SELECT %s::vector AS v) AS q "
            '{} ORDER BY score DESC, text COLLATE "C", start_offset, id LIMIT %s'
        ).format(self._table, filter_clause)
        parameters.append(k)
        with _reachable():
            rows = self._conn.execute(statement, parameters).fetchall()
        return [
            SearchHit(
                Chunk(
                    id=row[0],
                    document_id=row[1],
                    index=row[2],
                    text=row[3],
                    start=row[4],
                    end=row[5],
                    metadata=cast(Metadata, row[6]),
                ),
                float(row[7]),
            )
            for row in rows
        ]

    def drop(self) -> None:
        """Delete the collection's table and its registration. The store is unusable afterwards."""
        with self._conn.transaction():
            self._conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self._table))
            self._conn.execute("DELETE FROM rag_collections WHERE name = %s", (self._collection,))

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _set_up(self) -> None:
        with self._conn.transaction():
            # Serializes concurrent first-time setup of the same database.
            self._conn.execute(_SETUP_LOCK)
            self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS rag_collections ("
                "name text PRIMARY KEY, model_name text NOT NULL, dimensions integer NOT NULL)"
            )
            # Added after the first release of this table; NULL means "not recorded".
            self._conn.execute("ALTER TABLE rag_collections ADD COLUMN IF NOT EXISTS chunking text")
            self._conn.execute(
                "INSERT INTO rag_collections (name, model_name, dimensions, chunking) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (name) DO NOTHING",
                (self._collection, self._model_name, self._dimensions, self._chunking),
            )
            row = self._conn.execute(
                "SELECT model_name, dimensions, chunking FROM rag_collections WHERE name = %s",
                (self._collection,),
            ).fetchone()
            if row is None:  # pragma: no cover - inserted or present above
                raise StorageError(f"collection {self._collection!r} was not registered")
            if (row[0], row[1]) != (self._model_name, self._dimensions):
                raise EmbeddingMismatchError(
                    f"collection {self._collection!r} holds {row[0]} ({row[1]} dims), "
                    f"not {self._model_name} ({self._dimensions} dims)"
                )
            if self._chunking is None:
                self._chunking = row[2]
            elif row[2] is None:
                self._conn.execute(
                    "UPDATE rag_collections SET chunking = %s WHERE name = %s",
                    (self._chunking, self._collection),
                )
            elif row[2] != self._chunking:
                raise ChunkingMismatchError(
                    f"collection {self._collection!r} was built with chunking {row[2]}, "
                    f"not {self._chunking}"
                )
            self._conn.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {} ("
                    "id text PRIMARY KEY, document_id text NOT NULL, "
                    "chunk_index integer NOT NULL, text text NOT NULL, "
                    "start_offset integer NOT NULL, end_offset integer NOT NULL, "
                    "metadata jsonb NOT NULL, embedding vector({}) NOT NULL)"
                ).format(self._table, sql.Literal(self._dimensions))
            )

    def _normalize(self, vector: Vector) -> Vector:
        if len(vector) != self._dimensions:
            raise EmbeddingMismatchError(
                f"vector has {len(vector)} dimensions, store '{self._model_name}' "
                f"expects {self._dimensions}"
            )
        norm = math.sqrt(math.fsum(value * value for value in vector))
        if norm == 0.0:
            return [0.0] * self._dimensions
        return [value / norm for value in vector]


def list_collections(conninfo: str) -> list[CollectionInfo]:
    """Every registered collection with its chunk count, by name. Creates and changes nothing.

    Raises:
        StorageUnavailableError: the database cannot be reached.
    """
    with _connect(conninfo) as conn, _reachable():
        if not _registry_exists(conn):
            return []
        # to_jsonb: an older registry without the chunking column still lists.
        rows = conn.execute("SELECT to_jsonb(c) FROM rag_collections c ORDER BY name").fetchall()
        collections: list[CollectionInfo] = []
        for (row,) in rows:
            name = str(row["name"])
            collections.append(
                CollectionInfo(
                    name=name,
                    model_name=str(row["model_name"]),
                    dimensions=int(row["dimensions"]),
                    chunking=row.get("chunking"),
                    chunks=_count_chunks(conn, name),
                )
            )
    return collections


def drop_collection(conninfo: str, name: str) -> int | None:
    """Delete a collection's table and registration in one transaction.

    Returns how many chunks it held (0 for a registration without a table), or ``None`` when no
    collection of that name exists, in which case nothing is changed.

    Raises:
        ValueError: ``name`` is not a valid collection name.
        StorageUnavailableError: the database cannot be reached.
    """
    check_collection_name(name)
    with _connect(conninfo) as conn, _reachable(), conn.transaction():
        conn.execute(_SETUP_LOCK)  # not while another process sets the same collection up
        registered = _registry_exists(conn) and (
            conn.execute("SELECT 1 FROM rag_collections WHERE name = %s", (name,)).fetchone()
            is not None
        )
        chunks = _count_chunks(conn, name)
        if not registered and chunks is None:
            return None
        conn.execute(
            sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(f"rag_chunks_{name}"))
        )
        if registered:
            conn.execute("DELETE FROM rag_collections WHERE name = %s", (name,))
    return chunks or 0


def _connect(conninfo: str) -> psycopg.Connection[tuple[Any, ...]]:
    try:
        return psycopg.connect(conninfo, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS)
    except psycopg.OperationalError as error:
        raise StorageUnavailableError(f"cannot connect to PostgreSQL: {error}") from error


def _registry_exists(conn: psycopg.Connection[tuple[Any, ...]]) -> bool:
    row = conn.execute("SELECT to_regclass('rag_collections') IS NOT NULL").fetchone()
    return bool(row and row[0])


def _count_chunks(conn: psycopg.Connection[tuple[Any, ...]], name: str) -> int | None:
    """Rows in ``rag_chunks_<name>``, ``None`` if that table does not exist."""
    table = f"rag_chunks_{name}"
    found = conn.execute("SELECT to_regclass(quote_ident(%s)) IS NOT NULL", (table,)).fetchone()
    if not (found and found[0]):
        return None
    row = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))).fetchone()
    return int(row[0]) if row else 0


@contextmanager
def _reachable() -> Iterator[None]:
    """Report a lost or refused connection as :class:`StorageUnavailableError`."""
    try:
        yield
    except psycopg.OperationalError as error:
        raise StorageUnavailableError(f"PostgreSQL is unavailable: {error}") from error


def _literal(vector: Vector) -> str:
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"
