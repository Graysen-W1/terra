"""Embedded operational store for Terra's desktop distribution (WS5).

Implements :class:`terra.core.interfaces.MetadataStore` on **SQLite** (via apsw,
the same driver as the embedded vector index). This is the operational tier for
the single-user desktop form: it owns note metadata/scope, the **advisory
single-writer lock**, the **consistency ledger**, the **re-index queue**, and the
**BM25/FTS keyword leg** of hybrid retrieval.

It is *operational*, never the source of truth — every row is rebuildable from the
markdown tree. In particular the FTS index is **derived**: the store reads each
note's body from disk (``data_root`` + ``ledger.location.relpath``) and (re)indexes
a row only when the note's ``content_hash`` differs from what FTS last saw, so the
lexical leg stays consistent with markdown without the write path ever shipping
body text into the relational tier. :meth:`refresh_fts` is the entrypoint WS1's
reconciliation calls to repair/seed the FTS index.

Concurrency model: all access is serialized through one apsw connection (see
:class:`~terra.stores.embedded_vector.AsyncApsw`). That is correct and simple for
a single-process desktop app; the multi-user server form uses Postgres with a real
connection pool and row-level locks.
"""

from __future__ import annotations

import contextlib
import json
import secrets
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio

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
from terra.stores.embedded_vector import AsyncApsw

# ---------------------------------------------------------------------------
# datetime <-> text helpers (SQLite has no native tz-aware datetime).
# ---------------------------------------------------------------------------


def _iso(dt: datetime | None) -> str | None:
    """Serialize a tz-aware datetime to an ISO-8601 string in UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        raise StoreError("refusing to persist a naive datetime; expected UTC-aware")
    return dt.astimezone(UTC).isoformat()


def _parse(value: str | None) -> datetime | None:
    """Parse an ISO-8601 string back to a tz-aware UTC datetime."""
    if value is None:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _now(now: datetime | None) -> datetime:
    return now if now is not None else datetime.now(UTC)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    note_id          TEXT PRIMARY KEY,
    case_name        TEXT NOT NULL,
    project          TEXT NOT NULL,
    chat             TEXT NOT NULL,
    filename         TEXT,
    is_memory        INTEGER NOT NULL DEFAULT 0,
    content_hash     TEXT NOT NULL,
    index_status     TEXT NOT NULL,
    indexed_hash     TEXT,
    version          INTEGER NOT NULL DEFAULT 1,
    embedder_model   TEXT,
    embedder_dim     INTEGER,
    git_rev          TEXT,
    lock_owner       TEXT,
    lock_token       TEXT,
    lock_acquired_at TEXT,
    lock_expires_at  TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    indexed_at       TEXT,
    deleted_at       TEXT,
    error            TEXT
);
CREATE INDEX IF NOT EXISTS ledger_scope_idx ON ledger(case_name, project, chat);
CREATE INDEX IF NOT EXISTS ledger_status_idx ON ledger(index_status);

CREATE TABLE IF NOT EXISTS reindex_queue (
    note_id      TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    enqueued_at  TEXT NOT NULL,
    attempts     INTEGER NOT NULL DEFAULT 0,
    claimed_at   TEXT
);

-- Derived note metadata used by the keyword leg: type/tags/created come from the
-- note's frontmatter on disk, refreshed when content_hash changes. fts_hash is the
-- content_hash this row's FTS body was built from (NULL until indexed).
CREATE TABLE IF NOT EXISTS note_meta (
    note_id   TEXT PRIMARY KEY,
    note_type TEXT,
    created   TEXT,
    tags      TEXT,            -- JSON array
    fts_hash  TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS note_fts USING fts5(
    note_id UNINDEXED,
    body,
    tokenize = 'porter unicode61'
);
"""


# ---------------------------------------------------------------------------
# Write-path transaction
# ---------------------------------------------------------------------------


class _SqliteTransaction(MetadataTransaction):
    """The single relational transaction of the write path, over one apsw txn.

    ``run`` is the transaction-scoped executor yielded by ``AsyncApsw.transaction``;
    every statement here runs inside the same BEGIN/COMMIT and the connection is held
    exclusively for the transaction's duration.
    """

    def __init__(self, run: Any) -> None:
        self._run = run

    async def upsert_ledger_entry(self, entry: LedgerEntry) -> LedgerEntry:
        rows = await self._run(
            "SELECT version FROM ledger WHERE note_id = ?", (entry.note_id,)
        )
        if rows:
            current_version = int(rows[0][0])
            # Optimistic concurrency: the caller's entry.version must be the
            # successor of what is on disk, or a competing write landed first.
            if entry.version != current_version + 1:
                raise ConcurrencyError(
                    f"version conflict for note {entry.note_id}: expected "
                    f"{current_version + 1}, got {entry.version}"
                )
        elif entry.version != 1:
            raise ConcurrencyError(
                f"first write for note {entry.note_id} must be version 1, "
                f"got {entry.version}"
            )
        await self._run(_LEDGER_UPSERT, _ledger_params(entry))
        return entry

    async def record_location(self, location: NoteLocation) -> None:
        # Scope lives denormalized on the ledger row; ensure it agrees. (A dedicated
        # scope table is unnecessary for the embedded single-tenant form.)
        await self._run(
            "UPDATE ledger SET case_name = ?, project = ?, chat = ?, filename = ?, "
            "is_memory = ? WHERE note_id = ?",
            (
                location.case,
                location.project,
                location.chat,
                location.filename,
                1 if location.is_memory else 0,
                location.note_id,
            ),
        )

    async def enqueue_reindex(self, note_id: str, content_hash: str) -> None:
        await self._run(
            "INSERT INTO reindex_queue(note_id, content_hash, enqueued_at, attempts) "
            "VALUES (?, ?, ?, 0) "
            "ON CONFLICT(note_id) DO UPDATE SET "
            "  content_hash = excluded.content_hash, "
            "  enqueued_at = excluded.enqueued_at, "
            "  claimed_at = NULL",
            (note_id, content_hash, _iso(datetime.now(UTC))),
        )


# Ledger column order, shared by INSERT and row-mapping (DRY).
_LEDGER_COLUMNS = (
    "note_id",
    "case_name",
    "project",
    "chat",
    "filename",
    "is_memory",
    "content_hash",
    "index_status",
    "indexed_hash",
    "version",
    "embedder_model",
    "embedder_dim",
    "git_rev",
    "lock_owner",
    "lock_token",
    "lock_acquired_at",
    "lock_expires_at",
    "created_at",
    "updated_at",
    "indexed_at",
    "deleted_at",
    "error",
)
_LEDGER_SELECT = f"SELECT {', '.join(_LEDGER_COLUMNS)} FROM ledger"
_LEDGER_UPSERT = (
    f"INSERT INTO ledger({', '.join(_LEDGER_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _LEDGER_COLUMNS)}) "
    f"ON CONFLICT(note_id) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in _LEDGER_COLUMNS if c != "note_id")
)


def _ledger_params(entry: LedgerEntry) -> tuple[Any, ...]:
    loc = entry.location
    return (
        entry.note_id,
        loc.case,
        loc.project,
        loc.chat,
        loc.filename,
        1 if loc.is_memory else 0,
        entry.content_hash,
        entry.index_status.value,
        entry.indexed_hash,
        entry.version,
        entry.embedder_model,
        entry.embedder_dim,
        entry.git_rev,
        entry.lock_owner,
        None,  # lock_token is managed by the lock methods, not bulk upsert
        _iso(entry.lock_acquired_at),
        _iso(entry.lock_expires_at),
        _iso(entry.created_at),
        _iso(entry.updated_at),
        _iso(entry.indexed_at),
        _iso(entry.deleted_at),
        entry.error,
    )


def _row_to_entry(row: Sequence[Any]) -> LedgerEntry:
    (
        note_id,
        case_name,
        project,
        chat,
        filename,
        is_memory,
        content_hash,
        index_status,
        indexed_hash,
        version,
        embedder_model,
        embedder_dim,
        git_rev,
        lock_owner,
        _lock_token,
        lock_acquired_at,
        lock_expires_at,
        created_at,
        updated_at,
        indexed_at,
        deleted_at,
        error,
    ) = row
    return LedgerEntry(
        note_id=note_id,
        location=NoteLocation(
            case=case_name,
            project=project,
            chat=chat,
            note_id=note_id,
            filename=filename,
            is_memory=bool(is_memory),
        ),
        content_hash=content_hash,
        index_status=IndexStatus(index_status),
        indexed_hash=indexed_hash,
        version=int(version),
        embedder_model=embedder_model,
        embedder_dim=embedder_dim,
        git_rev=git_rev,
        lock_owner=lock_owner,
        lock_acquired_at=_parse(lock_acquired_at),
        lock_expires_at=_parse(lock_expires_at),
        created_at=_parse(created_at) or datetime.now(UTC),
        updated_at=_parse(updated_at) or datetime.now(UTC),
        indexed_at=_parse(indexed_at),
        deleted_at=_parse(deleted_at),
        error=error,
    )


# ---------------------------------------------------------------------------
# SqliteStore
# ---------------------------------------------------------------------------


class SqliteStore(MetadataStore):
    """SQLite implementation of :class:`MetadataStore` for the desktop form.

    Parameters
    ----------
    db_path:
        Path to the SQLite file (``":memory:"`` for tests). May be co-located with
        the :class:`~terra.stores.embedded_vector.SqliteVecIndex` file.
    data_root:
        Root of the markdown tree (the source of truth). Used to read note bodies
        and frontmatter for the derived FTS index. Optional: when absent, keyword
        search degrades to whatever has already been indexed and never reads disk.
    """

    def __init__(
        self,
        db_path: str | Path,
        *,
        data_root: str | Path | None = None,
        reindex_claim_ttl_seconds: float = 300.0,
    ) -> None:
        self._db = AsyncApsw(db_path)
        self._data_root = Path(data_root) if data_root is not None else None
        # Visibility timeout for re-index claims: a claimed job whose claim is
        # older than this is re-claimable. This is what prevents a FAILED job
        # (left on the queue with index_status=failed) or a crashed worker's
        # claim from staying claimed forever (= permanent index drift).
        self._claim_ttl = reindex_claim_ttl_seconds

    # -- lifecycle ----------------------------------------------------------

    async def initialize(self) -> None:
        await self._db.open()
        # executescript-equivalent: apsw runs multiple statements via execute.
        await self._db.execute(_SCHEMA)
        await self._migrate()

    async def _migrate(self) -> None:
        """Additive migrations for ledgers created before a column existed.

        CREATE TABLE IF NOT EXISTS does not add columns to a pre-existing table,
        so an older desktop DB needs an explicit ADD COLUMN. ``is_memory`` (default
        0) must persist or a memory note round-trips as is_memory=False, resolves
        to the chat root instead of memory/, and reconciliation false-tombstones it.
        """
        cols = {
            row[1]
            for row in await self._db.execute("PRAGMA table_info(ledger)")
        }
        if "is_memory" not in cols:
            await self._db.execute(
                "ALTER TABLE ledger ADD COLUMN is_memory INTEGER NOT NULL DEFAULT 0"
            )

    async def close(self) -> None:
        await self._db.close()

    # -- write-path transaction --------------------------------------------

    @contextlib.asynccontextmanager
    async def transaction(self) -> AsyncIterator[MetadataTransaction]:
        """Open the write-path transaction (commit on exit, rollback on exception)."""
        async with self._db.transaction() as run:
            yield _SqliteTransaction(run)

    # -- single-writer locking ---------------------------------------------

    async def acquire_lock(
        self, note_id: str, owner: str, *, ttl_seconds: float
    ) -> NoteLock:
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=ttl_seconds)
        token = secrets.token_hex(16)
        async with self._db.transaction() as run:
            rows = await run(
                "SELECT lock_owner, lock_expires_at FROM ledger WHERE note_id = ?",
                (note_id,),
            )
            if rows:
                cur_owner, cur_expires = rows[0]
                expires_at = _parse(cur_expires)
                held = (
                    cur_owner is not None
                    and expires_at is not None
                    and expires_at > now
                )
                if held and cur_owner != owner:
                    raise LockHeldError(
                        f"note {note_id} is locked by {cur_owner!r} until {cur_expires}"
                    )
                await run(
                    "UPDATE ledger SET lock_owner = ?, lock_token = ?, "
                    "lock_acquired_at = ?, lock_expires_at = ? WHERE note_id = ?",
                    (owner, token, _iso(now), _iso(expires), note_id),
                )
            else:
                # No ledger row yet (locking a not-yet-written note): create a
                # placeholder row so the lease has somewhere to live. The write
                # path fills in the real content on commit.
                await run(
                    "INSERT INTO ledger(note_id, case_name, project, chat, "
                    "content_hash, index_status, version, lock_owner, lock_token, "
                    "lock_acquired_at, lock_expires_at, created_at, updated_at) "
                    "VALUES (?, '', '', '', '', ?, 0, ?, ?, ?, ?, ?, ?)",
                    (
                        note_id,
                        IndexStatus.pending.value,
                        owner,
                        token,
                        _iso(now),
                        _iso(expires),
                        _iso(now),
                        _iso(now),
                    ),
                )
        return NoteLock(
            note_id=note_id,
            owner=owner,
            token=token,
            acquired_at=now,
            expires_at=expires,
        )

    async def refresh_lock(self, lock: NoteLock, *, ttl_seconds: float) -> NoteLock:
        now = datetime.now(UTC)
        expires = now + timedelta(seconds=ttl_seconds)
        async with self._db.transaction() as run:
            rows = await run(
                "SELECT lock_token, lock_expires_at FROM ledger WHERE note_id = ?",
                (lock.note_id,),
            )
            if not rows or rows[0][0] != lock.token:
                raise LockLostError(
                    f"lock token for note {lock.note_id} is no longer valid"
                )
            expires_at = _parse(rows[0][1])
            if expires_at is None or expires_at <= now:
                raise LockLostError(f"lock for note {lock.note_id} already expired")
            await run(
                "UPDATE ledger SET lock_expires_at = ? WHERE note_id = ?",
                (_iso(expires), lock.note_id),
            )
        return lock.model_copy(update={"acquired_at": now, "expires_at": expires})

    async def release_lock(self, lock: NoteLock) -> None:
        async with self._db.transaction() as run:
            rows = await run(
                "SELECT lock_token FROM ledger WHERE note_id = ?", (lock.note_id,)
            )
            if not rows or rows[0][0] != lock.token:
                raise LockLostError(
                    f"cannot release note {lock.note_id}: token invalid or already released"
                )
            await run(
                "UPDATE ledger SET lock_owner = NULL, lock_token = NULL, "
                "lock_acquired_at = NULL, lock_expires_at = NULL WHERE note_id = ?",
                (lock.note_id,),
            )

    async def reclaim_expired_locks(
        self, *, now: datetime | None = None
    ) -> Sequence[str]:
        cutoff = _now(now)
        async with self._db.transaction() as run:
            rows = await run(
                "SELECT note_id FROM ledger "
                "WHERE lock_owner IS NOT NULL AND lock_expires_at <= ?",
                (_iso(cutoff),),
            )
            reclaimed = [r[0] for r in rows]
            if reclaimed:
                await run(
                    "UPDATE ledger SET lock_owner = NULL, lock_token = NULL, "
                    "lock_acquired_at = NULL, lock_expires_at = NULL "
                    "WHERE lock_owner IS NOT NULL AND lock_expires_at <= ?",
                    (_iso(cutoff),),
                )
        return reclaimed

    # -- ledger reads -------------------------------------------------------

    async def get_ledger_entry(self, note_id: str) -> LedgerEntry | None:
        rows = await self._db.execute(
            f"{_LEDGER_SELECT} WHERE note_id = ?", (note_id,)
        )
        return _row_to_entry(rows[0]) if rows else None

    async def list_ledger_entries(
        self,
        *,
        scope: RetrievalFilter | None = None,
        statuses: Sequence[IndexStatus] | None = None,
    ) -> Sequence[LedgerEntry]:
        # The relevance dimensions (note_types/tags/created) live in note_meta,
        # which is disk-derived — so when scope uses them, refresh it first so the
        # candidate set this resolves matches keyword_search's scope EXACTLY (the
        # dense allowlist and keyword leg must agree). refresh_fts() itself calls
        # this method with scope=None, so this never recurses.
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
                    clauses.append(f"{column} = ?")
                    params.append(value)
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            clauses.append(f"ledger.index_status IN ({placeholders})")
            params.extend(s.value for s in statuses)

        join = ""
        if relevance and scope is not None:
            join = " LEFT JOIN note_meta m ON m.note_id = ledger.note_id"
            if scope.note_types:
                placeholders = ",".join("?" for _ in scope.note_types)
                clauses.append(f"m.note_type IN ({placeholders})")
                params.extend(t.value for t in scope.note_types)
            if scope.created_after is not None:
                clauses.append("m.created >= ?")
                params.append(_iso(scope.created_after))
            if scope.created_before is not None:
                clauses.append("m.created <= ?")
                params.append(_iso(scope.created_before))
            # AND-semantics on tags: every required tag must be present.
            for tag in scope.tags:
                clauses.append(
                    "EXISTS (SELECT 1 FROM json_each(m.tags) je WHERE je.value = ?)"
                )
                params.append(tag)

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        select_cols = ", ".join(f"ledger.{c}" for c in _LEDGER_COLUMNS)
        rows = await self._db.execute(
            f"SELECT {select_cols} FROM ledger{join}{where} ORDER BY ledger.note_id",
            params,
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
        sets = ["index_status = ?", "updated_at = ?"]
        params: list[Any] = [status.value, _iso(datetime.now(UTC))]
        if indexed_hash is not None:
            sets += ["indexed_hash = ?", "indexed_at = ?"]
            params += [indexed_hash, _iso(datetime.now(UTC))]
        if embedder_model is not None:
            sets.append("embedder_model = ?")
            params.append(embedder_model)
        if embedder_dim is not None:
            sets.append("embedder_dim = ?")
            params.append(embedder_dim)
        # Always set error (to NULL when clearing a previously-failed state).
        sets.append("error = ?")
        params.append(error)
        params.append(note_id)
        affected = await self._db.execute(
            f"UPDATE ledger SET {', '.join(sets)} WHERE note_id = ? RETURNING note_id",
            params,
        )
        if not affected:
            raise StoreError(f"no ledger row for note {note_id}")

    # -- re-index queue -----------------------------------------------------

    async def next_reindex_batch(self, *, limit: int) -> Sequence[ReindexJob]:
        if limit < 1:
            return []
        now_dt = datetime.now(UTC)
        now = _iso(now_dt)
        # Reclaim jobs that are unclaimed OR whose claim lease has expired (the
        # worker crashed, or the job failed and was left on the queue).
        cutoff = _iso(now_dt - timedelta(seconds=self._claim_ttl))
        async with self._db.transaction() as run:
            rows = await run(
                "SELECT note_id, content_hash, enqueued_at, attempts FROM reindex_queue "
                "WHERE claimed_at IS NULL OR claimed_at <= ? "
                "ORDER BY enqueued_at LIMIT ?",
                (cutoff, limit),
            )
            jobs = [
                ReindexJob(
                    note_id=r[0],
                    content_hash=r[1],
                    enqueued_at=_parse(r[2]) or datetime.now(UTC),
                    # The handed-out job reflects the post-claim attempt count.
                    attempts=int(r[3]) + 1,
                )
                for r in rows
            ]
            for job in jobs:
                # Claim atomically (inside the txn) so concurrent re-indexers do
                # not double-process; bump attempts for retry accounting.
                await run(
                    "UPDATE reindex_queue SET claimed_at = ?, attempts = attempts + 1 "
                    "WHERE note_id = ?",
                    (now, job.note_id),
                )
        return jobs

    async def complete_reindex(self, note_id: str, content_hash: str) -> None:
        await self._db.execute(
            "DELETE FROM reindex_queue WHERE note_id = ? AND content_hash = ?",
            (note_id, content_hash),
        )

    # -- reconciliation support --------------------------------------------

    async def tombstone(self, note_id: str, *, now: datetime | None = None) -> None:
        ts = _iso(_now(now))
        async with self._db.transaction() as run:
            await run(
                "UPDATE ledger SET index_status = ?, deleted_at = ?, updated_at = ? "
                "WHERE note_id = ?",
                (IndexStatus.tombstone.value, ts, ts, note_id),
            )
            # Purge derived FTS rows for the note (markdown deletion is handled by
            # the write path; the index is rebuildable so dropping rows is safe).
            await run("DELETE FROM note_fts WHERE note_id = ?", (note_id,))
            await run("DELETE FROM note_meta WHERE note_id = ?", (note_id,))
            await run("DELETE FROM reindex_queue WHERE note_id = ?", (note_id,))

    # -- keyword / BM25 / FTS search ---------------------------------------

    async def refresh_fts(self, *, note_ids: Sequence[str] | None = None) -> int:
        """(Re)build the derived FTS rows from markdown on disk.

        For each live (non-tombstone) ledger row whose ``content_hash`` differs
        from the hash FTS last indexed (``note_meta.fts_hash``), read the note's
        markdown, extract frontmatter (type/tags/created) + body, and refresh the
        FTS + metadata rows. Returns the number of notes refreshed. This is the
        hook WS1 reconciliation calls so the lexical index cannot drift from the
        markdown source of truth.
        """
        if self._data_root is None:
            return 0
        entries = await self.list_ledger_entries()
        wanted = set(note_ids) if note_ids is not None else None
        refreshed = 0
        for entry in entries:
            if entry.index_status is IndexStatus.tombstone:
                continue
            if wanted is not None and entry.note_id not in wanted:
                continue
            meta = await self._db.execute(
                "SELECT fts_hash FROM note_meta WHERE note_id = ?", (entry.note_id,)
            )
            if meta and meta[0][0] == entry.content_hash:
                continue  # already indexed at this hash
            parsed = await anyio.to_thread.run_sync(
                _read_note_from_disk, self._data_root, entry.location
            )
            if parsed is None:
                continue  # file missing on disk; reconciliation handles drift
            note_type, created, tags, body = parsed
            await self._reindex_fts_row(entry.note_id, body)
            await self._db.execute(
                "INSERT INTO note_meta(note_id, note_type, created, tags, fts_hash) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(note_id) DO UPDATE SET note_type = excluded.note_type, "
                "  created = excluded.created, tags = excluded.tags, "
                "  fts_hash = excluded.fts_hash",
                (
                    entry.note_id,
                    note_type,
                    created,
                    json.dumps(tags),
                    entry.content_hash,
                ),
            )
            refreshed += 1
        return refreshed

    async def _reindex_fts_row(self, note_id: str, body: str) -> None:
        async with self._db.transaction() as run:
            await run("DELETE FROM note_fts WHERE note_id = ?", (note_id,))
            await run(
                "INSERT INTO note_fts(note_id, body) VALUES (?, ?)", (note_id, body)
            )

    async def keyword_search(
        self, query: str, *, filters: RetrievalFilter | None = None, limit: int = 20
    ) -> Sequence[SearchResult]:
        if not query.strip() or limit < 1:
            return []
        # Make sure the derived FTS reflects the current markdown before querying.
        await self.refresh_fts()

        clauses = ["f.note_fts MATCH ?"]
        params: list[Any] = [_fts_query(query)]
        if filters is not None:
            for column, value in (
                ("l.case_name", filters.case),
                ("l.project", filters.project),
                ("l.chat", filters.chat),
            ):
                if value is not None:
                    clauses.append(f"{column} = ?")
                    params.append(value)
            if filters.note_types:
                placeholders = ",".join("?" for _ in filters.note_types)
                clauses.append(f"m.note_type IN ({placeholders})")
                params.extend(t.value for t in filters.note_types)
            if filters.created_after is not None:
                clauses.append("m.created >= ?")
                params.append(_iso(filters.created_after))
            if filters.created_before is not None:
                clauses.append("m.created <= ?")
                params.append(_iso(filters.created_before))
        # Exclude tombstoned notes from results.
        clauses.append("l.index_status != ?")
        params.append(IndexStatus.tombstone.value)
        params.append(limit)

        rows = await self._db.execute(
            "SELECT f.note_id, bm25(note_fts) AS rank, snippet(note_fts, 1, '[', ']', "
            "  '...', 12) AS snip, l.case_name, l.project, l.chat, l.filename, "
            "  l.git_rev, m.tags "
            "FROM note_fts f "
            "JOIN ledger l ON l.note_id = f.note_id "
            "LEFT JOIN note_meta m ON m.note_id = f.note_id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY rank LIMIT ?",
            params,
        )

        results: list[SearchResult] = []
        for note_id, rank, snip, case_name, project, chat, filename, git_rev, tags_json in rows:
            # bm25() returns more-negative = better; expose a positive score where
            # higher = better for downstream RRF/score fusion.
            tags = json.loads(tags_json) if tags_json else []
            if filters is not None and filters.tags:
                # Tag filter (AND) applied here since tags are a JSON array.
                if not set(filters.tags).issubset(set(tags)):
                    continue
            location = NoteLocation(
                case=case_name,
                project=project,
                chat=chat,
                note_id=note_id,
                filename=filename,
            )
            results.append(
                SearchResult(
                    note_id=note_id,
                    score=-float(rank),
                    provenance=Provenance(
                        note_id=note_id,
                        file_path=location.relpath,
                        git_rev=git_rev,
                    ),
                    snippet=snip or "",
                    matched_channels=[RetrievalChannel.keyword],
                )
            )
        return results


# ---------------------------------------------------------------------------
# Disk reads (markdown is the source of truth for the derived FTS index)
# ---------------------------------------------------------------------------


def _read_note_from_disk(
    data_root: Path, location: NoteLocation
) -> tuple[str | None, str | None, list[str], str] | None:
    """Read a note's frontmatter (type/created/tags) and body from disk.

    Returns ``(note_type, created_iso, tags, body)`` or ``None`` if the file is
    missing. Runs in a worker thread (blocking IO). Uses python-frontmatter so the
    parse matches WS2's on-disk format.
    """
    # Defense in depth: a malformed ledger location must not let us read outside
    # the markdown root (slug validation proper is WS2's, but reads stay contained).
    root = data_root.resolve()
    path = (data_root / location.relpath).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    import frontmatter

    post = frontmatter.load(str(path))
    meta = post.metadata
    note_type = meta.get("type")
    tags_raw = meta.get("tags") or []
    tags = [str(t) for t in tags_raw] if isinstance(tags_raw, list) else []
    return (
        str(note_type) if note_type is not None else None,
        _canonical_created(meta.get("created")),
        tags,
        post.content,
    )


def _canonical_created(value: object) -> str | None:
    """Normalize a frontmatter ``created`` value to canonical UTC ISO-8601.

    SQLite compares ``created`` as text, so lexicographic order must equal
    chronological order: that requires a single zero-padded, UTC, offset-bearing
    format for every row (and agreement with the Postgres timestamptz backend).
    A datetime (naive treated as UTC) or an ISO string is canonicalized; an
    unparseable value is returned as-is rather than dropped.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value))
        except ValueError:
            return str(value)  # non-ISO custom string: keep verbatim
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression.

    Each whitespace token is wrapped in double quotes (FTS5 string literals), which
    neutralizes the FTS5 query operators a raw user string could otherwise inject
    (``"`` is escaped by doubling). Tokens are OR-ed implicitly (AND semantics are
    too strict for keyword recall); ranking via bm25 surfaces the best matches.
    """
    tokens = query.split()
    quoted = [f'"{t.replace(chr(34), chr(34) * 2)}"' for t in tokens if t]
    return " OR ".join(quoted) if quoted else '""'
