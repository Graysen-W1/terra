"""Embedded vector index for Terra's desktop distribution (WS5).

Implements :class:`terra.core.interfaces.VectorIndex` on top of **sqlite-vec**: a
single-file, co-locatable vector index that needs no server — the simplest
sovereignty / ``.dmg`` story. Vectors live in a ``vec0`` virtual table keyed by
``chunk_id`` with ``note_id`` as a *partition key*, so "replace all chunks for a
note" and "delete a note" are single partition operations and stay idempotent
(crash-safe re-index).

Driver choice — **apsw**: the host's stdlib ``sqlite3`` on macOS is frequently
built without ``enable_load_extension``, which sqlite-vec requires. apsw bundles
a modern SQLite (with FTS5 and extension loading) so the embedded stores behave
identically on a dev machine and inside the bundled ``.dmg``.

The index is the *derived* tier: 100% rebuildable from the markdown source of
truth. It never holds the only copy of anything.

Scope filtering: ``EmbeddedChunk`` carries no case/project/chat/tags/type/date,
so the dense leg restricts to an allowed ``note_ids`` candidate set resolved
relationally by the caller (WS3 fusion, via the MetadataStore) — matching the
project rule "filter relationally; the vector index sees only the surviving
candidate scope." Passing those candidates is an optional extension to
:meth:`search` (a superset of the interface).
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

import anyio

from terra.core.interfaces import StoreError, VectorIndex
from terra.core.models import (
    EmbeddedChunk,
    Provenance,
    RetrievalChannel,
    RetrievalFilter,
    ScoredChunk,
)

# ---------------------------------------------------------------------------
# Async apsw connection helper (shared by the embedded MetadataStore too).
# ---------------------------------------------------------------------------


class AsyncApsw:
    """A thin async wrapper over a single apsw SQLite connection.

    SQLite is synchronous; Terra's interfaces are async. Every call is run in a
    worker thread (``anyio.to_thread``) and serialized through a single lock, so
    the one connection is never touched concurrently and a multi-statement
    transaction holds the connection exclusively for its whole duration. This is
    the right model for the *embedded, single-process* desktop form; the server
    form uses a real connection pool (Postgres).

    Set ``load_vec=True`` to load the sqlite-vec extension on the connection.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        load_vec: bool = False,
        pragmas: Sequence[str] = (),
    ) -> None:
        self._path = str(path)
        self._load_vec = load_vec
        self._pragmas = tuple(pragmas)
        self._conn: Any | None = None
        self._lock = anyio.Lock()

    async def open(self) -> None:
        if self._conn is not None:
            return
        self._conn = await anyio.to_thread.run_sync(self._open_sync)

    def _open_sync(self) -> Any:
        try:
            import apsw
        except ImportError as exc:  # pragma: no cover - exercised via packaging
            raise StoreError(
                "apsw is required for the embedded SQLite backends; install the "
                "'desktop' extra (pip install 'terra[desktop]')"
            ) from exc

        # ``cache=shared`` is unnecessary; a private connection is simpler and we
        # serialize access ourselves. WAL keeps readers from blocking the writer.
        conn = apsw.Connection(self._path)
        if self._load_vec:
            try:
                import sqlite_vec
            except ImportError as exc:  # pragma: no cover
                raise StoreError(
                    "sqlite-vec is required for the embedded vector index; "
                    "install the 'desktop' extra"
                ) from exc
            conn.enable_load_extension(True)
            try:
                sqlite_vec.load(conn)
            finally:
                conn.enable_load_extension(False)
        # Durable, concurrency-friendly defaults. Memory DBs reject WAL — skip it.
        if self._path != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        for pragma in self._pragmas:
            conn.execute(pragma)
        return conn

    async def close(self) -> None:
        conn = self._conn
        if conn is None:
            return
        self._conn = None
        await anyio.to_thread.run_sync(conn.close)

    def _require(self) -> Any:
        if self._conn is None:
            raise StoreError("connection is not open; call initialize() first")
        return self._conn

    async def execute(
        self, sql: str, params: Sequence[Any] | None = None
    ) -> list[tuple[Any, ...]]:
        """Run one statement and return all rows. Acquires the connection lock."""
        async with self._lock:
            return await self._execute_locked(sql, params)

    async def _execute_locked(
        self, sql: str, params: Sequence[Any] | None = None
    ) -> list[tuple[Any, ...]]:
        conn = self._require()

        def run() -> list[tuple[Any, ...]]:
            cur = conn.execute(sql, tuple(params) if params else ())
            return list(cur)

        return await anyio.to_thread.run_sync(run)

    async def executemany(
        self, sql: str, seq_of_params: Iterable[Sequence[Any]]
    ) -> None:
        rows = [tuple(p) for p in seq_of_params]
        if not rows:
            return
        async with self._lock:
            conn = self._require()

            def run() -> None:
                conn.executemany(sql, rows)

            await anyio.to_thread.run_sync(run)

    @contextlib.asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        """Hold the connection exclusively across a BEGIN/COMMIT.

        Yields a callable ``run(sql, params)`` that executes within the
        transaction. Commits on clean exit, rolls back on exception.
        """
        async with self._lock:
            conn = self._require()
            # BEGIN IMMEDIATE takes the write lock up front. Under WAL with multiple
            # PROCESSES (e.g. the crash harness) a deferred BEGIN that reads then
            # writes can fail to upgrade (SQLITE_BUSY_SNAPSHOT); IMMEDIATE + the
            # busy_timeout serializes cross-process writers cleanly instead.
            await anyio.to_thread.run_sync(lambda: conn.execute("BEGIN IMMEDIATE"))
            try:
                async def run(
                    sql: str, params: Sequence[Any] | None = None
                ) -> list[tuple[Any, ...]]:
                    def _r() -> list[tuple[Any, ...]]:
                        return list(conn.execute(sql, tuple(params) if params else ()))

                    return await anyio.to_thread.run_sync(_r)

                yield run
            except BaseException:
                await anyio.to_thread.run_sync(lambda: conn.execute("ROLLBACK"))
                raise
            else:
                await anyio.to_thread.run_sync(lambda: conn.execute("COMMIT"))


# ---------------------------------------------------------------------------
# Vector serialization
# ---------------------------------------------------------------------------


def _serialize(vector: Sequence[float]) -> bytes:
    """Pack a float vector into sqlite-vec's compact float32 blob."""
    import sqlite_vec

    return bytes(sqlite_vec.serialize_float32(list(vector)))


# ---------------------------------------------------------------------------
# SqliteVecIndex
# ---------------------------------------------------------------------------


class SqliteVecIndex(VectorIndex):
    """sqlite-vec implementation of :class:`VectorIndex` for the desktop form.

    Parameters
    ----------
    db_path:
        Path to the SQLite file (``":memory:"`` for tests). May be the *same*
        file as the desktop :class:`~terra.stores.sqlite_store.SqliteStore`
        (co-located), since the vector table is namespaced.
    embedding_dim:
        Vector width; the ``vec0`` table is created for exactly this dimension.
        A mismatch on upsert fails loudly (a wrong-dim vector must never enter
        the index).
    table:
        Base name for the index tables (override only to run several indexes in
        one file).
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        embedding_dim: int,
        table: str = "vec_chunks",
    ) -> None:
        if embedding_dim < 1:
            raise StoreError(f"embedding_dim must be >= 1, got {embedding_dim}")
        # The table name is interpolated into DDL/DML (it cannot be bound as a
        # parameter), so constrain it to a plain identifier as a guard even though
        # it is developer-set, not user input.
        if not table.isidentifier():
            raise StoreError(f"table must be a valid identifier, got {table!r}")
        self._embedding_dim = embedding_dim
        self._vec_table = table
        self._meta_table = f"{table}_meta"
        self._db = AsyncApsw(db_path, load_vec=True)

    # -- lifecycle ----------------------------------------------------------

    async def initialize(self) -> None:
        await self._db.open()
        # The vec0 virtual table holds the vectors, partitioned by note_id so a
        # whole note's chunks are inserted/deleted as one partition. A companion
        # table stores chunk text + provenance breadcrumb for result assembly.
        await self._db.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._vec_table} USING vec0("
            f"  chunk_id TEXT PRIMARY KEY,"
            f"  note_id TEXT PARTITION KEY,"
            f"  embedding FLOAT[{self._embedding_dim}]"
            f")"
        )
        await self._db.execute(
            f"CREATE TABLE IF NOT EXISTS {self._meta_table} ("
            f"  chunk_id TEXT PRIMARY KEY,"
            f"  note_id TEXT NOT NULL,"
            f"  ordinal INTEGER NOT NULL,"
            f"  text TEXT NOT NULL,"
            f"  heading_breadcrumb TEXT NOT NULL,"  # JSON array
            f"  char_start INTEGER,"
            f"  char_end INTEGER"
            f")"
        )
        await self._db.execute(
            f"CREATE INDEX IF NOT EXISTS {self._meta_table}_note_idx "
            f"ON {self._meta_table}(note_id)"
        )

    async def close(self) -> None:
        await self._db.close()

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    # -- mutations (idempotent, keyed by note_id) --------------------------

    async def upsert_note_chunks(
        self, note_id: str, chunks: Sequence[EmbeddedChunk]
    ) -> None:
        # Validate dimensions up front so a bad batch is rejected atomically,
        # before we mutate anything.
        for ec in chunks:
            if len(ec.vector) != self._embedding_dim:
                raise StoreError(
                    f"chunk {ec.chunk.chunk_id} has {len(ec.vector)}-dim vector; "
                    f"index dimension is {self._embedding_dim}"
                )
            if ec.chunk.note_id != note_id:
                raise StoreError(
                    f"chunk {ec.chunk.chunk_id} note_id {ec.chunk.note_id!r} != "
                    f"upsert note_id {note_id!r}"
                )

        import json

        async with self._db.transaction() as run:
            # Replace-by-note: delete the note's whole partition, then insert.
            await run(
                f"DELETE FROM {self._vec_table} WHERE note_id = ?", (note_id,)
            )
            await run(
                f"DELETE FROM {self._meta_table} WHERE note_id = ?", (note_id,)
            )
            for ec in chunks:
                c = ec.chunk
                await run(
                    f"INSERT INTO {self._vec_table}(chunk_id, note_id, embedding) "
                    f"VALUES (?, ?, ?)",
                    (c.chunk_id, note_id, _serialize(ec.vector)),
                )
                await run(
                    f"INSERT INTO {self._meta_table}"
                    f"(chunk_id, note_id, ordinal, text, heading_breadcrumb, "
                    f" char_start, char_end) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        c.chunk_id,
                        note_id,
                        c.ordinal,
                        c.text,
                        json.dumps(c.heading_breadcrumb),
                        c.char_start,
                        c.char_end,
                    ),
                )

    async def delete_note(self, note_id: str) -> None:
        async with self._db.transaction() as run:
            await run(f"DELETE FROM {self._vec_table} WHERE note_id = ?", (note_id,))
            await run(f"DELETE FROM {self._meta_table} WHERE note_id = ?", (note_id,))

    async def clear(self) -> None:
        async with self._db.transaction() as run:
            await run(f"DELETE FROM {self._vec_table}")
            await run(f"DELETE FROM {self._meta_table}")

    # -- query --------------------------------------------------------------

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        note_ids: Collection[str] | None = None,
        filters: RetrievalFilter | None = None,
        limit: int = 20,
    ) -> Sequence[ScoredChunk]:
        """Dense KNN over the index.

        ``note_ids`` (optional, beyond the base interface) restricts the search
        to a candidate set the caller resolved relationally from ``filters``
        (case/project/chat/tags/type/date). When given it is enforced via the
        ``note_id`` partition key. Scope fields on ``filters`` that the index
        cannot see on its own (everything but note membership) are expected to
        have already shaped ``note_ids``; see the module docstring.
        """
        if len(query_vector) != self._embedding_dim:
            raise StoreError(
                f"query vector is {len(query_vector)}-dim; index dimension is "
                f"{self._embedding_dim}"
            )
        if limit < 1:
            return []
        # An explicitly empty candidate set means "nothing is in scope".
        if note_ids is not None and len(note_ids) == 0:
            return []

        import json

        params: list[Any] = [_serialize(query_vector), limit]
        where = "v.embedding MATCH ? AND k = ?"
        if note_ids is not None:
            placeholders = ",".join("?" for _ in note_ids)
            where += f" AND v.note_id IN ({placeholders})"
            params.extend(note_ids)

        rows = await self._db.execute(
            f"SELECT v.chunk_id, v.note_id, v.distance, m.ordinal, m.text, "
            f"       m.heading_breadcrumb "
            f"FROM {self._vec_table} v "
            f"JOIN {self._meta_table} m ON m.chunk_id = v.chunk_id "
            f"WHERE {where} "
            f"ORDER BY v.distance",
            params,
        )

        results: list[ScoredChunk] = []
        for chunk_id, note_id, distance, _ordinal, text, breadcrumb_json in rows:
            breadcrumb = json.loads(breadcrumb_json) if breadcrumb_json else []
            results.append(
                ScoredChunk(
                    chunk_id=chunk_id,
                    note_id=note_id,
                    # Cosine distance -> similarity score (vectors are unit-norm,
                    # so distance in [0, 2]); higher is better for fusion.
                    score=_distance_to_score(distance),
                    channel=RetrievalChannel.dense,
                    text=text,
                    provenance=Provenance(
                        note_id=note_id,
                        file_path="",  # filled by the fusion layer from the ledger
                        heading_breadcrumb=breadcrumb,
                        chunk_id=chunk_id,
                    ),
                )
            )
        return results

    async def count(self) -> int:
        rows = await self._db.execute(f"SELECT count(*) FROM {self._vec_table}")
        return int(rows[0][0])

    # -- helpers for reconciliation / tests --------------------------------

    async def note_ids(self) -> set[str]:
        """Distinct note ids currently represented in the index.

        Reconciliation uses this to find vectors orphaned from the ledger.
        """
        rows = await self._db.execute(
            f"SELECT DISTINCT note_id FROM {self._meta_table}"
        )
        return {r[0] for r in rows}

    async def snapshot(self) -> dict[str, list[tuple[str, int, str]]]:
        """Deterministic content map: ``note_id -> sorted [(chunk_id, ordinal, text)]``.

        Used by the consistency proof to assert an index rebuilt from markdown is
        equivalent to the one before. Excludes the raw float vectors (float storage
        is not a reliable equality key); chunk identity + text is the rebuild signal
        and the embedder is deterministic for a given body.
        """
        rows = await self._db.execute(
            f"SELECT note_id, chunk_id, ordinal, text FROM {self._meta_table} "
            f"ORDER BY note_id, chunk_id"
        )
        out: dict[str, list[tuple[str, int, str]]] = {}
        for note_id, chunk_id, ordinal, text in rows:
            out.setdefault(note_id, []).append((chunk_id, int(ordinal), text))
        return out


def _distance_to_score(distance: float) -> float:
    """Map sqlite-vec L2 distance on unit vectors to a bounded similarity.

    For L2-normalized vectors, ``cosine = 1 - d^2 / 2``. We expose that cosine as
    the channel score so RRF (rank-based) and any score-aware consumer agree on
    "higher is better".
    """
    return 1.0 - (distance * distance) / 2.0
