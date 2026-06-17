"""Reference store implementations + a deterministic indexer for proving the WS1 protocol.

These are **test doubles**, not production backends (WS5 owns ``terra/stores``). They exist so
the consistency protocol can be exercised and *proven* end-to-end without taking a dependency
on Postgres/Qdrant/sqlite-vec:

* :class:`ReferenceSqliteStore` — a real, durable :class:`~terra.core.interfaces.MetadataStore`
  on SQLite in **WAL** mode with ``BEGIN IMMEDIATE`` write transactions and an advisory
  lease table. This is exactly the *desktop* concurrency model from the spec, so multiple OS
  processes can hammer it and a ``SIGKILL`` mid-write leaves a recoverable database.
* :class:`FileVectorIndex` — a :class:`~terra.core.interfaces.VectorIndex` backed by one
  atomically-written JSON file per note. Derived and disposable, like any vector tier.
* :class:`DeterministicIndexer` — chunks a note by markdown structure and embeds each chunk
  with a hash-derived vector, so a rebuild is byte-for-byte reproducible and the proof can
  assert "rebuilt index == markdown".
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

from terra.core.interfaces import (
    ConcurrencyError,
    LockHeldError,
    LockLostError,
    MetadataStore,
    MetadataTransaction,
    VectorIndex,
)
from terra.core.models import (
    Chunk,
    EmbeddedChunk,
    IndexStatus,
    LedgerEntry,
    Note,
    NoteLocation,
    NoteLock,
    Provenance,
    ReindexJob,
    RetrievalFilter,
    ScoredChunk,
    SearchResult,
    utcnow,
)

# ---------------------------------------------------------------------------
# Deterministic indexer (stands in for WS3's chunker + ONNX embedder)
# ---------------------------------------------------------------------------


class DeterministicIndexer:
    """Chunks a note on blank-line boundaries and embeds each chunk deterministically.

    The embedding is a hash of the chunk text projected into ``dim`` floats — no model, fully
    reproducible — so re-indexing the same body always yields identical vectors. That is what
    lets the proof compare a freshly rebuilt index against the one built incrementally.
    """

    model = "harness-fake-embedder-v1"

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    @property
    def embedding_dim(self) -> int:
        return self.dim

    async def chunk_and_embed(self, note: Note) -> Sequence[EmbeddedChunk]:
        chunks: list[EmbeddedChunk] = []
        for ordinal, text in enumerate(_split_paragraphs(note.body)):
            chunk = Chunk(
                chunk_id=f"{note.id}:{ordinal}",
                note_id=note.id,
                ordinal=ordinal,
                text=text,
                heading_breadcrumb=[],
            )
            chunks.append(EmbeddedChunk(chunk=chunk, vector=self._embed(text)))
        return chunks

    def _embed(self, text: str) -> list[float]:
        raw = b""
        # Stretch the digest deterministically until we have enough bytes for `dim` floats.
        counter = 0
        while len(raw) < self.dim:
            raw += hashlib.sha256(f"{counter}:{text}".encode()).digest()
            counter += 1
        return [raw[i] / 255.0 for i in range(self.dim)]


def _split_paragraphs(body: str) -> list[str]:
    paras = [p.strip() for p in body.replace("\r\n", "\n").split("\n\n")]
    return [p for p in paras if p]


# ---------------------------------------------------------------------------
# Reference VectorIndex — one atomically-written JSON file per note
# ---------------------------------------------------------------------------


class FileVectorIndex(VectorIndex):
    """Derived vector index backed by ``<root>/<note_id>.json`` files.

    Mutations are keyed by ``note_id`` and idempotent: upserting replaces the whole file
    atomically (temp + ``rename``), so a retry after a crash mid-write converges.
    """

    def __init__(self, root: Path | str, *, dim: int) -> None:
        self._root = Path(root)
        self._dim = dim

    async def initialize(self) -> None:
        self._root.mkdir(parents=True, exist_ok=True)

    async def close(self) -> None:  # nothing to release
        return None

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def _path(self, note_id: str) -> Path:
        return self._root / f"{note_id}.json"

    async def upsert_note_chunks(self, note_id: str, chunks: Sequence[EmbeddedChunk]) -> None:
        self._root.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "chunk_id": c.chunk.chunk_id,
                "note_id": c.chunk.note_id,
                "ordinal": c.chunk.ordinal,
                "text": c.chunk.text,
                "heading_breadcrumb": c.chunk.heading_breadcrumb,
                "vector": c.vector,
            }
            for c in chunks
        ]
        path = self._path(note_id)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    async def delete_note(self, note_id: str) -> None:
        try:
            self._path(note_id).unlink()
        except FileNotFoundError:
            pass  # idempotent

    async def clear(self) -> None:
        if not self._root.exists():
            return
        for path in self._root.glob("*.json"):
            path.unlink()

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        note_ids: Collection[str] | None = None,
        filters: RetrievalFilter | None = None,
        limit: int = 20,
    ) -> Sequence[ScoredChunk]:
        allow = set(note_ids) if note_ids is not None else None
        scored: list[ScoredChunk] = []
        for note_id, rows in self._load_all().items():
            if allow is not None and note_id not in allow:
                continue
            for row in rows:
                scored.append(
                    ScoredChunk(
                        chunk_id=row["chunk_id"],
                        note_id=note_id,
                        score=_cosine(query_vector, row["vector"]),
                        channel="dense",
                        text=row["text"],
                        provenance=Provenance(
                            note_id=note_id,
                            file_path="",
                            heading_breadcrumb=row["heading_breadcrumb"],
                            chunk_id=row["chunk_id"],
                        ),
                    )
                )
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:limit]

    async def count(self) -> int:
        return sum(len(rows) for rows in self._load_all().values())

    def snapshot(self) -> dict[str, list[dict]]:
        """Return the full index contents keyed by note id (for proof comparisons)."""
        return self._load_all()

    def _load_all(self) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        if not self._root.exists():
            return out
        for path in sorted(self._root.glob("*.json")):
            try:
                out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                continue
        return out


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------------------
# Reference MetadataStore — SQLite (WAL) with advisory leases + reindex queue
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    note_id TEXT PRIMARY KEY,
    case_name TEXT NOT NULL, project TEXT NOT NULL, chat TEXT NOT NULL, filename TEXT,
    is_memory INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT NOT NULL,
    index_status TEXT NOT NULL,
    indexed_hash TEXT,
    version INTEGER NOT NULL,
    embedder_model TEXT, embedder_dim INTEGER,
    git_rev TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    indexed_at TEXT, deleted_at TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS locks (
    note_id TEXT PRIMARY KEY, owner TEXT NOT NULL, token TEXT NOT NULL,
    acquired_at TEXT NOT NULL, expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reindex_queue (
    note_id TEXT NOT NULL, content_hash TEXT NOT NULL,
    enqueued_at TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, claimed_at TEXT,
    PRIMARY KEY (note_id, content_hash)
);
CREATE TABLE IF NOT EXISTS scope (
    case_name TEXT NOT NULL, project TEXT NOT NULL, chat TEXT NOT NULL,
    PRIMARY KEY (case_name, project, chat)
);
"""


class ReferenceSqliteStore(MetadataStore):
    """A durable reference ``MetadataStore`` on SQLite (WAL) — the desktop concurrency model.

    Safe for multiple OS processes: WAL + ``BEGIN IMMEDIATE`` + ``busy_timeout`` serialize
    writers, and the advisory lease lives in the ``locks`` table so it can guard a note
    *before* its ledger row exists (the first write).
    """

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, timeout=30.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")  # durability across crashes
        self._conn.execute("PRAGMA busy_timeout=30000")

    async def initialize(self) -> None:
        self._conn.executescript(_SCHEMA)

    async def close(self) -> None:
        self._conn.close()

    # -- write-path transaction --------------------------------------------

    def transaction(self):  # returns an async context manager
        return self._transaction()

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[MetadataTransaction]:
        self._conn.execute("BEGIN IMMEDIATE")
        tx = _SqliteTransaction(self._conn)
        try:
            yield tx
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    # -- advisory leases ----------------------------------------------------

    async def acquire_lock(self, note_id: str, owner: str, *, ttl_seconds: float) -> NoteLock:
        now = utcnow()
        expires = now + timedelta(seconds=ttl_seconds)
        token = uuid.uuid4().hex
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT owner, expires_at FROM locks WHERE note_id=?", (note_id,)
            ).fetchone()
            if row is not None:
                held_owner = row["owner"]
                expires_at = datetime.fromisoformat(row["expires_at"])
                if expires_at > now and held_owner != owner:
                    self._conn.execute("ROLLBACK")
                    raise LockHeldError(
                        f"note {note_id} locked by {held_owner} until {expires_at.isoformat()}"
                    )
            self._conn.execute(
                "INSERT INTO locks(note_id, owner, token, acquired_at, expires_at) "
                "VALUES(?,?,?,?,?) "
                "ON CONFLICT(note_id) DO UPDATE SET owner=excluded.owner, token=excluded.token, "
                "acquired_at=excluded.acquired_at, expires_at=excluded.expires_at",
                (note_id, owner, token, now.isoformat(), expires.isoformat()),
            )
            self._conn.execute("COMMIT")
        except LockHeldError:
            raise
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        return NoteLock(
            note_id=note_id, owner=owner, token=token, acquired_at=now, expires_at=expires
        )

    async def refresh_lock(self, lock: NoteLock, *, ttl_seconds: float) -> NoteLock:
        expires = utcnow() + timedelta(seconds=ttl_seconds)
        cur = self._conn.execute(
            "UPDATE locks SET expires_at=? WHERE note_id=? AND token=?",
            (expires.isoformat(), lock.note_id, lock.token),
        )
        if cur.rowcount == 0:
            raise LockLostError(f"lock token for {lock.note_id} is no longer valid")
        return lock.model_copy(update={"expires_at": expires})

    async def release_lock(self, lock: NoteLock) -> None:
        cur = self._conn.execute(
            "DELETE FROM locks WHERE note_id=? AND token=?", (lock.note_id, lock.token)
        )
        if cur.rowcount == 0:
            raise LockLostError(f"lock token for {lock.note_id} is no longer valid")

    async def reclaim_expired_locks(self, *, now: datetime | None = None) -> Sequence[str]:
        now = now or utcnow()
        rows = self._conn.execute(
            "SELECT note_id FROM locks WHERE expires_at <= ?", (now.isoformat(),)
        ).fetchall()
        ids = [r["note_id"] for r in rows]
        self._conn.execute("DELETE FROM locks WHERE expires_at <= ?", (now.isoformat(),))
        return ids

    # -- ledger reads / status ---------------------------------------------

    async def get_ledger_entry(self, note_id: str) -> LedgerEntry | None:
        row = self._conn.execute("SELECT * FROM ledger WHERE note_id=?", (note_id,)).fetchone()
        return _row_to_entry(row) if row else None

    async def list_ledger_entries(
        self,
        *,
        scope: RetrievalFilter | None = None,
        statuses: Sequence[IndexStatus] | None = None,
    ) -> Sequence[LedgerEntry]:
        clauses: list[str] = []
        params: list[object] = []
        if scope is not None:
            scoped = (("case_name", scope.case), ("project", scope.project), ("chat", scope.chat))
            for col, val in scoped:
                if val is not None:
                    clauses.append(f"{col}=?")
                    params.append(val)
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            clauses.append(f"index_status IN ({placeholders})")
            params.extend(s.value for s in statuses)
        sql = "SELECT * FROM ledger"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        rows = self._conn.execute(sql, params).fetchall()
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
        now = utcnow().isoformat()
        sets = ["index_status=?", "updated_at=?", "error=?"]
        params: list[object] = [status.value, now, error]
        if indexed_hash is not None:
            sets += ["indexed_hash=?", "indexed_at=?"]
            params += [indexed_hash, now]
        if embedder_model is not None:
            sets.append("embedder_model=?")
            params.append(embedder_model)
        if embedder_dim is not None:
            sets.append("embedder_dim=?")
            params.append(embedder_dim)
        params.append(note_id)
        self._conn.execute(f"UPDATE ledger SET {', '.join(sets)} WHERE note_id=?", params)

    # -- reindex queue ------------------------------------------------------

    async def next_reindex_batch(self, *, limit: int) -> Sequence[ReindexJob]:
        rows = self._conn.execute(
            "SELECT note_id, content_hash, enqueued_at, attempts FROM reindex_queue "
            "ORDER BY enqueued_at LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            ReindexJob(
                note_id=r["note_id"],
                content_hash=r["content_hash"],
                enqueued_at=datetime.fromisoformat(r["enqueued_at"]),
                attempts=r["attempts"],
            )
            for r in rows
        ]

    async def complete_reindex(self, note_id: str, content_hash: str) -> None:
        self._conn.execute(
            "DELETE FROM reindex_queue WHERE note_id=? AND content_hash=?", (note_id, content_hash)
        )

    # -- reconciliation -----------------------------------------------------

    async def tombstone(self, note_id: str, *, now: datetime | None = None) -> None:
        ts = (now or utcnow()).isoformat()
        self._conn.execute(
            "UPDATE ledger SET index_status=?, deleted_at=?, updated_at=? WHERE note_id=?",
            (IndexStatus.tombstone.value, ts, ts, note_id),
        )

    # -- keyword search -----------------------------------------------------

    async def keyword_search(
        self, query: str, *, filters: RetrievalFilter | None = None, limit: int = 20
    ) -> Sequence[SearchResult]:
        # The reference store does not hold note bodies (markdown does), so it cannot do real
        # BM25. WS3/WS5 implement FTS5/Postgres FTS; the consistency proof does not exercise
        # lexical retrieval, so this returns no hits by design.
        return []


class _SqliteTransaction(MetadataTransaction):
    """Operations within one ``BEGIN IMMEDIATE`` transaction (write-path durability boundary)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    async def upsert_ledger_entry(self, entry: LedgerEntry) -> LedgerEntry:
        existing = self._conn.execute(
            "SELECT version FROM ledger WHERE note_id=?", (entry.note_id,)
        ).fetchone()
        if existing is not None:
            # Optimistic concurrency: the new version must be exactly one past what's stored.
            if entry.version != existing["version"] + 1:
                raise ConcurrencyError(
                    f"version conflict on {entry.note_id}: stored={existing['version']} "
                    f"incoming={entry.version}"
                )
        elif entry.version != 1:
            raise ConcurrencyError(f"first write of {entry.note_id} must be version 1")
        self._conn.execute(
            "INSERT INTO ledger(note_id, case_name, project, chat, filename, is_memory, "
            "content_hash, "
            "index_status, indexed_hash, version, embedder_model, embedder_dim, git_rev, "
            "created_at, updated_at, indexed_at, deleted_at, error) "
            "VALUES(:note_id,:case_name,:project,:chat,:filename,:is_memory,:content_hash,:index_status,"
            ":indexed_hash,:version,:embedder_model,:embedder_dim,:git_rev,:created_at,"
            ":updated_at,:indexed_at,:deleted_at,:error) "
            "ON CONFLICT(note_id) DO UPDATE SET case_name=excluded.case_name, "
            "project=excluded.project, "
            "chat=excluded.chat, filename=excluded.filename, is_memory=excluded.is_memory, "
            "content_hash=excluded.content_hash, "
            "index_status=excluded.index_status, indexed_hash=excluded.indexed_hash, "
            "version=excluded.version, embedder_model=excluded.embedder_model, "
            "embedder_dim=excluded.embedder_dim, git_rev=excluded.git_rev, "
            "updated_at=excluded.updated_at, indexed_at=excluded.indexed_at, "
            "deleted_at=excluded.deleted_at, error=excluded.error",
            _entry_to_params(entry),
        )
        return entry

    async def record_location(self, location: NoteLocation) -> None:
        self._conn.execute(
            "INSERT INTO scope(case_name, project, chat) VALUES(?,?,?) "
            "ON CONFLICT(case_name, project, chat) DO NOTHING",
            (location.case, location.project, location.chat),
        )

    async def enqueue_reindex(self, note_id: str, content_hash: str) -> None:
        self._conn.execute(
            "INSERT INTO reindex_queue(note_id, content_hash, enqueued_at, attempts) "
            "VALUES(?,?,?,0) ON CONFLICT(note_id, content_hash) DO NOTHING",
            (note_id, content_hash, utcnow().isoformat()),
        )


# ---------------------------------------------------------------------------
# Row <-> model helpers
# ---------------------------------------------------------------------------


def _row_to_entry(row: sqlite3.Row) -> LedgerEntry:
    return LedgerEntry(
        note_id=row["note_id"],
        location=NoteLocation(
            case=row["case_name"],
            project=row["project"],
            chat=row["chat"],
            note_id=row["note_id"],
            filename=row["filename"],
            is_memory=bool(row["is_memory"]),
        ),
        content_hash=row["content_hash"],
        index_status=IndexStatus(row["index_status"]),
        indexed_hash=row["indexed_hash"],
        version=row["version"],
        embedder_model=row["embedder_model"],
        embedder_dim=row["embedder_dim"],
        git_rev=row["git_rev"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        indexed_at=datetime.fromisoformat(row["indexed_at"]) if row["indexed_at"] else None,
        deleted_at=datetime.fromisoformat(row["deleted_at"]) if row["deleted_at"] else None,
        error=row["error"],
    )


def _entry_to_params(entry: LedgerEntry) -> dict[str, object]:
    return {
        "note_id": entry.note_id,
        "case_name": entry.location.case,
        "project": entry.location.project,
        "chat": entry.location.chat,
        "filename": entry.location.filename,
        "is_memory": 1 if entry.location.is_memory else 0,
        "content_hash": entry.content_hash,
        "index_status": entry.index_status.value,
        "indexed_hash": entry.indexed_hash,
        "version": entry.version,
        "embedder_model": entry.embedder_model,
        "embedder_dim": entry.embedder_dim,
        "git_rev": entry.git_rev,
        "created_at": entry.created_at.isoformat(),
        "updated_at": entry.updated_at.isoformat(),
        "indexed_at": entry.indexed_at.isoformat() if entry.indexed_at else None,
        "deleted_at": entry.deleted_at.isoformat() if entry.deleted_at else None,
        "error": entry.error,
    }


__all__ = [
    "DeterministicIndexer",
    "FileVectorIndex",
    "ReferenceSqliteStore",
]
