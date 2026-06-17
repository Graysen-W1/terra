"""Server-distribution operational store for Terra (WS5).

Implements :class:`terra.core.interfaces.MetadataStore` on **PostgreSQL** (via
``asyncpg``) — the operational tier for the multi-user, on-prem Docker form. It
owns note metadata/scope, the advisory single-writer lock, the consistency
ledger, the re-index queue, and the BM25/keyword leg (Postgres full-text search).

This mirrors the embedded :class:`~terra.stores.sqlite_store.SqliteStore` exactly
in behaviour and SQL shape (so the two distributions stay consistent), differing
only where the engine differs:

* a real connection **pool** (genuine multi-writer concurrency), not one
  serialized connection;
* native ``timestamptz`` / ``jsonb`` instead of ISO-8601 text;
* Postgres FTS (``tsvector`` + ``ts_rank_cd``) for the keyword leg, still
  **derived** from markdown on disk (``data_root`` + ``content_hash``-gated
  refresh — the write path never ships body text into the relational tier);
* a per-row advisory lock backed by the same ledger columns + token, so a crashed
  writer's lease is reclaimable.

Like the embedded store, the FTS index is rebuildable; :meth:`refresh_fts` is the
hook WS1 reconciliation calls so the lexical index can't drift from markdown.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from terra.core.interfaces import (
    ConcurrencyError,
    LockHeldError,
    LockLostError,
    MetadataStore,
    MetadataTransaction,
    StoreError,
)
from terra.core.models import (
    IndexStatus,
    LedgerEntry,
    NoteLocation,
    NoteLock,
    Provenance,
    ReindexJob,
    RetrievalChannel,
    RetrievalFilter,
    SearchResult,
)
from terra.stores.sqlite_store import _read_note_from_disk

if TYPE_CHECKING:
    import asyncpg

# ---------------------------------------------------------------------------
# Schema (Postgres dialect)
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    note_id          TEXT PRIMARY KEY,
    case_name        TEXT NOT NULL,
    project          TEXT NOT NULL,
    chat             TEXT NOT NULL,
    filename         TEXT,
    is_memory        BOOLEAN NOT NULL DEFAULT FALSE,
    content_hash     TEXT NOT NULL,
    index_status     TEXT NOT NULL,
    indexed_hash     TEXT,
    version          BIGINT NOT NULL DEFAULT 1,
    embedder_model   TEXT,
    embedder_dim     INTEGER,
    git_rev          TEXT,
    lock_owner       TEXT,
    lock_token       TEXT,
    lock_acquired_at TIMESTAMPTZ,
    lock_expires_at  TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL,
    updated_at       TIMESTAMPTZ NOT NULL,
    indexed_at       TIMESTAMPTZ,
    deleted_at       TIMESTAMPTZ,
    error            TEXT
);
CREATE INDEX IF NOT EXISTS ledger_scope_idx ON ledger(case_name, project, chat);
CREATE INDEX IF NOT EXISTS ledger_status_idx ON ledger(index_status);

CREATE TABLE IF NOT EXISTS reindex_queue (
    note_id      TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    enqueued_at  TIMESTAMPTZ NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    claimed_at   TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS note_meta (
    note_id   TEXT PRIMARY KEY,
    note_type TEXT,
    created   TIMESTAMPTZ,
    tags      JSONB NOT NULL DEFAULT '[]'::jsonb,
    fts_hash  TEXT,
    body      TEXT NOT NULL DEFAULT '',
    body_tsv  TSVECTOR
);
CREATE INDEX IF NOT EXISTS note_meta_tsv_idx ON note_meta USING GIN(body_tsv);
"""


# Ledger columns shared by INSERT and row-mapping (DRY).
_LEDGER_COLUMNS = (
    "note_id", "case_name", "project", "chat", "filename", "is_memory",
    "content_hash", "index_status", "indexed_hash", "version", "embedder_model",
    "embedder_dim", "git_rev", "lock_owner", "lock_token", "lock_acquired_at",
    "lock_expires_at", "created_at", "updated_at", "indexed_at", "deleted_at",
    "error",
)
_LEDGER_SELECT = f"SELECT {', '.join(_LEDGER_COLUMNS)} FROM ledger"
_LEDGER_UPSERT = (
    f"INSERT INTO ledger({', '.join(_LEDGER_COLUMNS)}) "
    f"VALUES ({', '.join(f'${i + 1}' for i in range(len(_LEDGER_COLUMNS)))}) "
    f"ON CONFLICT(note_id) DO UPDATE SET "
    + ", ".join(f"{c} = EXCLUDED.{c}" for c in _LEDGER_COLUMNS if c != "note_id")
)


def _ledger_params(entry: LedgerEntry) -> tuple[Any, ...]:
    loc = entry.location
    return (
        entry.note_id, loc.case, loc.project, loc.chat, loc.filename, loc.is_memory,
        entry.content_hash, entry.index_status.value, entry.indexed_hash,
        entry.version, entry.embedder_model, entry.embedder_dim, entry.git_rev,
        entry.lock_owner, None,  # lock_token managed by lock methods
        entry.lock_acquired_at, entry.lock_expires_at, entry.created_at,
        entry.updated_at, entry.indexed_at, entry.deleted_at, entry.error,
    )


def _row_to_entry(row: Any) -> LedgerEntry:
    return LedgerEntry(
        note_id=row["note_id"],
        location=NoteLocation(
            case=row["case_name"], project=row["project"], chat=row["chat"],
            note_id=row["note_id"], filename=row["filename"],
            is_memory=row["is_memory"],
        ),
        content_hash=row["content_hash"],
        index_status=IndexStatus(row["index_status"]),
        indexed_hash=row["indexed_hash"],
        version=int(row["version"]),
        embedder_model=row["embedder_model"],
        embedder_dim=row["embedder_dim"],
        git_rev=row["git_rev"],
        lock_owner=row["lock_owner"],
        lock_acquired_at=row["lock_acquired_at"],
        lock_expires_at=row["lock_expires_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        indexed_at=row["indexed_at"],
        deleted_at=row["deleted_at"],
        error=row["error"],
    )


# ---------------------------------------------------------------------------
# Write-path transaction
# ---------------------------------------------------------------------------


class _PostgresTransaction(MetadataTransaction):
    """The write-path transaction, bound to one pooled connection inside a txn."""

    def __init__(self, conn: asyncpg.Connection) -> None:
        self._conn = conn

    async def upsert_ledger_entry(self, entry: LedgerEntry) -> LedgerEntry:
        current = await self._conn.fetchval(
            "SELECT version FROM ledger WHERE note_id = $1 FOR UPDATE", entry.note_id
        )
        if current is not None:
            if entry.version != int(current) + 1:
                raise ConcurrencyError(
                    f"version conflict for note {entry.note_id}: expected "
                    f"{int(current) + 1}, got {entry.version}"
                )
        elif entry.version != 1:
            raise ConcurrencyError(
                f"first write for note {entry.note_id} must be version 1, "
                f"got {entry.version}"
            )
        await self._conn.execute(_LEDGER_UPSERT, *_ledger_params(entry))
        return entry

    async def record_location(self, location: NoteLocation) -> None:
        await self._conn.execute(
            "UPDATE ledger SET case_name = $1, project = $2, chat = $3, "
            "filename = $4, is_memory = $5 WHERE note_id = $6",
            location.case, location.project, location.chat, location.filename,
            location.is_memory, location.note_id,
        )

    async def enqueue_reindex(self, note_id: str, content_hash: str) -> None:
        await self._conn.execute(
            "INSERT INTO reindex_queue(note_id, content_hash, enqueued_at, attempts) "
            "VALUES ($1, $2, $3, 0) "
            "ON CONFLICT(note_id) DO UPDATE SET content_hash = EXCLUDED.content_hash, "
            "  enqueued_at = EXCLUDED.enqueued_at, claimed_at = NULL",
            note_id, content_hash, datetime.now(UTC),
        )


# ---------------------------------------------------------------------------
# PostgresStore
# ---------------------------------------------------------------------------


class PostgresStore(MetadataStore):
    """PostgreSQL implementation of :class:`MetadataStore` for the server form.

    Parameters
    ----------
    dsn:
        Postgres connection string (e.g. ``postgresql://user:pass@host/db``).
    data_root:
        Root of the markdown tree (source of truth) for the derived FTS index.
    pool:
        Inject a pre-built ``asyncpg.Pool``; takes precedence over ``dsn``.
    min_size / max_size:
        Connection-pool bounds when this store creates the pool.
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        data_root: str | Path | None = None,
        pool: asyncpg.Pool | None = None,
        min_size: int = 1,
        max_size: int = 10,
        reindex_claim_ttl_seconds: float = 300.0,
    ) -> None:
        if dsn is None and pool is None:
            raise StoreError("PostgresStore needs a dsn or a pool")
        self._dsn = dsn
        self._data_root = Path(data_root) if data_root is not None else None
        self._pool = pool
        self._owns_pool = pool is None
        self._min_size = min_size
        self._max_size = max_size
        # Visibility timeout for re-index claims; see SqliteStore. Prevents a
        # failed/crashed claim from staying claimed forever (permanent drift).
        self._claim_ttl = reindex_claim_ttl_seconds

    # -- lifecycle ----------------------------------------------------------

    async def initialize(self) -> None:
        if self._pool is None:
            try:
                import asyncpg
            except ImportError as exc:  # pragma: no cover - exercised via packaging
                raise StoreError(
                    "asyncpg is required for the Postgres store; install the "
                    "'server' extra (pip install 'terra[server]')"
                ) from exc
            self._pool = await asyncpg.create_pool(
                self._dsn, min_size=self._min_size, max_size=self._max_size
            )
        await self._pool.execute(_SCHEMA)
        # Additive migration for ledgers created before is_memory existed: a memory
        # note must persist is_memory or it round-trips to the chat root and
        # reconciliation false-tombstones it. IF NOT EXISTS makes this idempotent.
        await self._pool.execute(
            "ALTER TABLE ledger ADD COLUMN IF NOT EXISTS is_memory BOOLEAN "
            "NOT NULL DEFAULT FALSE"
        )

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            await self._pool.close()
            self._pool = None

    def _require(self) -> asyncpg.Pool:
        if self._pool is None:
            raise StoreError("Postgres store is not initialized; call initialize()")
        return self._pool

    # -- write-path transaction --------------------------------------------

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[MetadataTransaction]:
        pool = self._require()
        async with pool.acquire() as conn, conn.transaction():
            yield _PostgresTransaction(conn)

    # -- single-writer locking ---------------------------------------------

    async def acquire_lock(
        self, note_id: str, owner: str, *, ttl_seconds: float
    ) -> NoteLock:
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=ttl_seconds)
        token = secrets.token_hex(16)
        pool = self._require()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT lock_owner, lock_expires_at FROM ledger "
                "WHERE note_id = $1 FOR UPDATE",
                note_id,
            )
            if row is not None:
                held = (
                    row["lock_owner"] is not None
                    and row["lock_expires_at"] is not None
                    and row["lock_expires_at"] > now
                )
                if held and row["lock_owner"] != owner:
                    raise LockHeldError(
                        f"note {note_id} is locked by {row['lock_owner']!r}"
                    )
                await conn.execute(
                    "UPDATE ledger SET lock_owner = $1, lock_token = $2, "
                    "lock_acquired_at = $3, lock_expires_at = $4 WHERE note_id = $5",
                    owner, token, now, expires, note_id,
                )
            else:
                await conn.execute(
                    "INSERT INTO ledger(note_id, case_name, project, chat, "
                    "content_hash, index_status, version, lock_owner, lock_token, "
                    "lock_acquired_at, lock_expires_at, created_at, updated_at) "
                    "VALUES ($1, '', '', '', '', $2, 0, $3, $4, $5, $6, $7, $7)",
                    note_id, IndexStatus.pending.value, owner, token, now, expires,
                    now,
                )
        return NoteLock(
            note_id=note_id, owner=owner, token=token, acquired_at=now,
            expires_at=expires,
        )

    async def refresh_lock(self, lock: NoteLock, *, ttl_seconds: float) -> NoteLock:
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=ttl_seconds)
        pool = self._require()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT lock_token, lock_expires_at FROM ledger "
                "WHERE note_id = $1 FOR UPDATE",
                lock.note_id,
            )
            if row is None or row["lock_token"] != lock.token:
                raise LockLostError(
                    f"lock token for note {lock.note_id} is no longer valid"
                )
            if row["lock_expires_at"] is None or row["lock_expires_at"] <= now:
                raise LockLostError(f"lock for note {lock.note_id} already expired")
            await conn.execute(
                "UPDATE ledger SET lock_expires_at = $1 WHERE note_id = $2",
                expires, lock.note_id,
            )
        return lock.model_copy(update={"acquired_at": now, "expires_at": expires})

    async def release_lock(self, lock: NoteLock) -> None:
        pool = self._require()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT lock_token FROM ledger WHERE note_id = $1 FOR UPDATE",
                lock.note_id,
            )
            if row is None or row["lock_token"] != lock.token:
                raise LockLostError(
                    f"cannot release note {lock.note_id}: token invalid or released"
                )
            await conn.execute(
                "UPDATE ledger SET lock_owner = NULL, lock_token = NULL, "
                "lock_acquired_at = NULL, lock_expires_at = NULL WHERE note_id = $1",
                lock.note_id,
            )

    async def reclaim_expired_locks(
        self, *, now: datetime | None = None
    ) -> Sequence[str]:
        cutoff = now if now is not None else datetime.now(UTC)
        pool = self._require()
        rows = await pool.fetch(
            "UPDATE ledger SET lock_owner = NULL, lock_token = NULL, "
            "lock_acquired_at = NULL, lock_expires_at = NULL "
            "WHERE lock_owner IS NOT NULL AND lock_expires_at <= $1 "
            "RETURNING note_id",
            cutoff,
        )
        return [r["note_id"] for r in rows]

    # -- ledger reads -------------------------------------------------------

    async def get_ledger_entry(self, note_id: str) -> LedgerEntry | None:
        pool = self._require()
        row = await pool.fetchrow(f"{_LEDGER_SELECT} WHERE note_id = $1", note_id)
        return _row_to_entry(row) if row is not None else None

    async def list_ledger_entries(
        self,
        *,
        scope: RetrievalFilter | None = None,
        statuses: Sequence[IndexStatus] | None = None,
    ) -> Sequence[LedgerEntry]:
        # Relevance dims (note_types/tags/created) live in disk-derived note_meta;
        # refresh it first when scope uses them so this candidate set matches
        # keyword_search's scope EXACTLY. refresh_fts() calls this with scope=None,
        # so it never recurses.
        relevance = scope is not None and (
            bool(scope.note_types)
            or bool(scope.tags)
            or scope.created_after is not None
            or scope.created_before is not None
        )
        if relevance:
            await self.refresh_fts()

        clauses: list[str] = []
        params: list[Any] = []
        if scope is not None:
            for column, value in (
                ("ledger.case_name", scope.case),
                ("ledger.project", scope.project),
                ("ledger.chat", scope.chat),
            ):
                if value is not None:
                    params.append(value)
                    clauses.append(f"{column} = ${len(params)}")
        if statuses:
            params.append([s.value for s in statuses])
            clauses.append(f"ledger.index_status = ANY(${len(params)})")

        join = ""
        if relevance and scope is not None:
            join = " LEFT JOIN note_meta m ON m.note_id = ledger.note_id"
            if scope.note_types:
                params.append([t.value for t in scope.note_types])
                clauses.append(f"m.note_type = ANY(${len(params)})")
            if scope.created_after is not None:
                params.append(scope.created_after)
                clauses.append(f"m.created >= ${len(params)}")
            if scope.created_before is not None:
                params.append(scope.created_before)
                clauses.append(f"m.created <= ${len(params)}")
            if scope.tags:
                params.append(json.dumps(scope.tags))
                clauses.append(f"m.tags @> ${len(params)}::jsonb")

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        select_cols = ", ".join(f"ledger.{c}" for c in _LEDGER_COLUMNS)
        pool = self._require()
        rows = await pool.fetch(
            f"SELECT {select_cols} FROM ledger{join}{where} ORDER BY ledger.note_id",
            *params,
        )
        return [_row_to_entry(r) for r in rows]

    async def set_index_status(
        self,
        note_id: str,
        status: IndexStatus,
        *,
        indexed_hash: str | None = None,
        embedder_model: str | None = None,
        embedder_dim: int | None = None,
        error: str | None = None,
    ) -> None:
        sets = ["index_status = $1", "updated_at = $2"]
        params: list[Any] = [status.value, datetime.now(UTC)]
        if indexed_hash is not None:
            params.append(indexed_hash)
            sets.append(f"indexed_hash = ${len(params)}")
            params.append(datetime.now(UTC))
            sets.append(f"indexed_at = ${len(params)}")
        if embedder_model is not None:
            params.append(embedder_model)
            sets.append(f"embedder_model = ${len(params)}")
        if embedder_dim is not None:
            params.append(embedder_dim)
            sets.append(f"embedder_dim = ${len(params)}")
        params.append(error)
        sets.append(f"error = ${len(params)}")
        params.append(note_id)
        pool = self._require()
        result = await pool.execute(
            f"UPDATE ledger SET {', '.join(sets)} WHERE note_id = ${len(params)}",
            *params,
        )
        # asyncpg returns a status string like "UPDATE 1"; 0 means no such note.
        if result.endswith(" 0"):
            raise StoreError(f"no ledger row for note {note_id}")

    # -- re-index queue -----------------------------------------------------

    async def next_reindex_batch(self, *, limit: int) -> Sequence[ReindexJob]:
        if limit < 1:
            return []
        pool = self._require()
        async with pool.acquire() as conn, conn.transaction():
            now = datetime.now(UTC)
            cutoff = now - timedelta(seconds=self._claim_ttl)
            # SKIP LOCKED lets concurrent re-indexers claim disjoint batches;
            # the cutoff reclaims expired/failed claims (visibility timeout).
            rows = await conn.fetch(
                "SELECT note_id, content_hash, enqueued_at, attempts "
                "FROM reindex_queue WHERE claimed_at IS NULL OR claimed_at <= $1 "
                "ORDER BY enqueued_at LIMIT $2 FOR UPDATE SKIP LOCKED",
                cutoff, limit,
            )
            jobs: list[ReindexJob] = []
            for r in rows:
                await conn.execute(
                    "UPDATE reindex_queue SET claimed_at = $1, attempts = attempts + 1 "
                    "WHERE note_id = $2",
                    now, r["note_id"],
                )
                jobs.append(
                    ReindexJob(
                        note_id=r["note_id"],
                        content_hash=r["content_hash"],
                        enqueued_at=r["enqueued_at"],
                        attempts=int(r["attempts"]) + 1,
                    )
                )
        return jobs

    async def complete_reindex(self, note_id: str, content_hash: str) -> None:
        pool = self._require()
        await pool.execute(
            "DELETE FROM reindex_queue WHERE note_id = $1 AND content_hash = $2",
            note_id, content_hash,
        )

    # -- reconciliation support --------------------------------------------

    async def tombstone(self, note_id: str, *, now: datetime | None = None) -> None:
        ts = now if now is not None else datetime.now(UTC)
        pool = self._require()
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "UPDATE ledger SET index_status = $1, deleted_at = $2, updated_at = $2 "
                "WHERE note_id = $3",
                IndexStatus.tombstone.value, ts, note_id,
            )
            await conn.execute("DELETE FROM note_meta WHERE note_id = $1", note_id)
            await conn.execute(
                "DELETE FROM reindex_queue WHERE note_id = $1", note_id
            )

    # -- keyword / FTS search ----------------------------------------------

    async def refresh_fts(self, *, note_ids: Sequence[str] | None = None) -> int:
        """(Re)build derived FTS rows from markdown on disk; see SqliteStore.

        Returns the number of notes refreshed. The hook WS1 reconciliation calls.
        """
        if self._data_root is None:
            return 0
        import anyio

        entries = await self.list_ledger_entries()
        wanted = set(note_ids) if note_ids is not None else None
        pool = self._require()
        refreshed = 0
        for entry in entries:
            if entry.index_status is IndexStatus.tombstone:
                continue
            if wanted is not None and entry.note_id not in wanted:
                continue
            existing = await pool.fetchval(
                "SELECT fts_hash FROM note_meta WHERE note_id = $1", entry.note_id
            )
            if existing == entry.content_hash:
                continue
            parsed = await anyio.to_thread.run_sync(
                _read_note_from_disk, self._data_root, entry.location
            )
            if parsed is None:
                continue
            note_type, created, tags, body = parsed
            created_dt = _parse_dt(created)
            await pool.execute(
                "INSERT INTO note_meta(note_id, note_type, created, tags, fts_hash, "
                "  body, body_tsv) VALUES ($1, $2, $3, $4::jsonb, $5, $6, "
                "  to_tsvector('english', $6)) "
                "ON CONFLICT(note_id) DO UPDATE SET note_type = EXCLUDED.note_type, "
                "  created = EXCLUDED.created, tags = EXCLUDED.tags, "
                "  fts_hash = EXCLUDED.fts_hash, body = EXCLUDED.body, "
                "  body_tsv = EXCLUDED.body_tsv",
                entry.note_id, note_type, created_dt, json.dumps(tags),
                entry.content_hash, body,
            )
            refreshed += 1
        return refreshed

    async def keyword_search(
        self, query: str, *, filters: RetrievalFilter | None = None, limit: int = 20
    ) -> Sequence[SearchResult]:
        if not query.strip() or limit < 1:
            return []
        await self.refresh_fts()

        params: list[Any] = [query]
        clauses = ["m.body_tsv @@ plainto_tsquery('english', $1)"]
        clauses.append("l.index_status != 'tombstone'")
        if filters is not None:
            for column, value in (
                ("l.case_name", filters.case),
                ("l.project", filters.project),
                ("l.chat", filters.chat),
            ):
                if value is not None:
                    params.append(value)
                    clauses.append(f"{column} = ${len(params)}")
            if filters.note_types:
                params.append([t.value for t in filters.note_types])
                clauses.append(f"m.note_type = ANY(${len(params)})")
            if filters.created_after is not None:
                params.append(filters.created_after)
                clauses.append(f"m.created >= ${len(params)}")
            if filters.created_before is not None:
                params.append(filters.created_before)
                clauses.append(f"m.created <= ${len(params)}")
            if filters.tags:
                # All tags must be present (AND) — jsonb containment.
                params.append(json.dumps(filters.tags))
                clauses.append(f"m.tags @> ${len(params)}::jsonb")
        params.append(limit)
        pool = self._require()
        rows = await pool.fetch(
            "SELECT l.note_id, "
            "  ts_rank_cd(m.body_tsv, plainto_tsquery('english', $1)) AS rank, "
            "  ts_headline('english', m.body, plainto_tsquery('english', $1), "
            "    'MaxFragments=1, MaxWords=18, MinWords=5') AS snip, "
            "  l.case_name, l.project, l.chat, l.filename, l.git_rev "
            "FROM note_meta m JOIN ledger l ON l.note_id = m.note_id "
            f"WHERE {' AND '.join(clauses)} "
            f"ORDER BY rank DESC LIMIT ${len(params)}",
            *params,
        )
        results: list[SearchResult] = []
        for r in rows:
            location = NoteLocation(
                case=r["case_name"], project=r["project"], chat=r["chat"],
                note_id=r["note_id"], filename=r["filename"],
            )
            results.append(
                SearchResult(
                    note_id=r["note_id"],
                    score=float(r["rank"]),
                    provenance=Provenance(
                        note_id=r["note_id"], file_path=location.relpath,
                        git_rev=r["git_rev"],
                    ),
                    snippet=r["snip"] or "",
                    matched_channels=[RetrievalChannel.keyword],
                )
            )
        return results


def _parse_dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
