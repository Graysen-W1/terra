"""Terra storage interfaces — the seam that makes the core storage-agnostic.

The engine talks to storage ONLY through the two abstract base classes here:

* :class:`MetadataStore` — the operational/relational tier. Owns metadata, tenancy/scope,
  the **advisory single-writer lock**, the **consistency ledger**, the **re-index queue**,
  and keyword (BM25/FTS) search.
* :class:`VectorIndex` — the derived semantic index. Stores embedded chunks and answers
  dense similarity queries. Always rebuildable from markdown.

Two concrete pairs implement these (WS5): Postgres + Qdrant (server) and SQLite + sqlite-vec
(desktop). **No module under ``terra.core`` may import a concrete backend** — backends are
injected. Keeping the surface here small and explicit is what lets the same core ship as both
a Docker server and a double-click ``.dmg``.

All methods are ``async`` (the core is async/FastAPI). Implementations must be **idempotent
keyed by ``note_id``** wherever the consistency protocol replays an operation after a crash
(see ``docs/consistency-spec.md``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import datetime

from terra.core.models import (
    EmbeddedChunk,
    IndexStatus,
    LedgerEntry,
    NoteLocation,
    NoteLock,
    ReindexJob,
    RetrievalFilter,
    ScoredChunk,
    SearchResult,
)

# ---------------------------------------------------------------------------
# Exception hierarchy (see docs/conventions.md — no silent failures)
# ---------------------------------------------------------------------------


class TerraError(Exception):
    """Base class for all Terra errors. Catch this to handle anything Terra raises."""


class StoreError(TerraError):
    """A storage backend failed in a way the caller cannot recover from locally."""


class LockHeldError(TerraError):
    """Raised when a note's single-writer lock is held by another (live) owner.

    Callers must back off or reject the write — they must NOT write the stores directly.
    """


class LockLostError(TerraError):
    """Raised when releasing/refreshing a lock with a token that is no longer valid
    (e.g. the lease expired and was reclaimed by reconciliation)."""


class NoteNotFoundError(TerraError):
    """The requested note id has no ledger entry."""


class ConcurrencyError(TerraError):
    """Optimistic-concurrency check failed (``version`` mismatch) — a competing write
    landed first. Resolve via the lock + ledger, never via a git merge."""


# ---------------------------------------------------------------------------
# Write-path transaction
# ---------------------------------------------------------------------------


class MetadataTransaction(ABC):
    """The single relational transaction that forms the durability boundary of a write.

    The write path, after atomically renaming the markdown temp file into place, opens one
    transaction and within it upserts note metadata + the ledger row (new ``content_hash``,
    ``index_status=pending``, bumped ``version``). Commit == durability boundary. The
    re-index is enqueued *after* commit (outside this txn) so a crash can at worst leave a
    ``pending``/``stale`` note — never a vector hit pointing at a note that was never durable.

    Used as ``async with store.transaction() as tx: ...``. Exiting normally commits; an
    exception rolls back.
    """

    @abstractmethod
    async def upsert_ledger_entry(self, entry: LedgerEntry) -> LedgerEntry:
        """Insert or update the note's ledger row. Returns the persisted entry (with the
        new ``version``). Raises :class:`ConcurrencyError` if the expected version is stale."""

    @abstractmethod
    async def record_location(self, location: NoteLocation) -> None:
        """Ensure the case/project/chat scope rows exist for this note's location."""

    @abstractmethod
    async def enqueue_reindex(self, note_id: str, content_hash: str) -> None:
        """Stage a re-index job to be made visible on commit. (The job is only *dispatched*
        after the surrounding transaction commits.)"""


# ---------------------------------------------------------------------------
# MetadataStore — operational/relational tier
# ---------------------------------------------------------------------------


class MetadataStore(ABC):
    """Operational tier: metadata, scope/tenancy, locking, the consistency ledger, the
    re-index queue, and keyword (BM25/FTS) search.

    This is where concurrency is resolved (advisory single-writer lease per note) and where
    drift is detected (ledger ``content_hash`` vs. on-disk hash). It is *operational*, never
    the source of truth — every row here is rebuildable from the markdown tree.
    """

    # -- lifecycle ----------------------------------------------------------

    @abstractmethod
    async def initialize(self) -> None:
        """Create/migrate schema and open connections. Idempotent."""

    @abstractmethod
    async def close(self) -> None:
        """Release all resources."""

    # -- write-path transaction --------------------------------------------

    @abstractmethod
    def transaction(self) -> AbstractAsyncContextManager[MetadataTransaction]:
        """Open the write-path transaction (commit on exit, rollback on exception)."""

    # -- single-writer locking (advisory lease; never git) ------------------

    @abstractmethod
    async def acquire_lock(
        self, note_id: str, owner: str, *, ttl_seconds: float
    ) -> NoteLock:
        """Acquire the single-writer lease for ``note_id``.

        Returns a :class:`NoteLock` whose ``token`` must be presented to release/refresh.
        Raises :class:`LockHeldError` if a non-expired lease is held by another owner. An
        expired lease (crashed writer) is reclaimable.
        """

    @abstractmethod
    async def refresh_lock(self, lock: NoteLock, *, ttl_seconds: float) -> NoteLock:
        """Extend a held lease. Raises :class:`LockLostError` if the token is no longer valid."""

    @abstractmethod
    async def release_lock(self, lock: NoteLock) -> None:
        """Release a held lease. Raises :class:`LockLostError` if the token is no longer valid."""

    @abstractmethod
    async def reclaim_expired_locks(self, *, now: datetime | None = None) -> Sequence[str]:
        """Clear leases whose ``lock_expires_at`` is in the past (crashed writers). Returns the
        note ids reclaimed. Called by reconciliation at startup and periodically."""

    # -- ledger reads -------------------------------------------------------

    @abstractmethod
    async def get_ledger_entry(self, note_id: str) -> LedgerEntry | None:
        """Return the note's ledger row, or ``None`` if absent."""

    @abstractmethod
    async def list_ledger_entries(
        self,
        *,
        scope: RetrievalFilter | None = None,
        statuses: Sequence[IndexStatus] | None = None,
    ) -> Sequence[LedgerEntry]:
        """List ledger rows, optionally filtered by scope and/or index status.

        Reconciliation uses this (with no filter) to walk every row and compare against disk.
        """

    @abstractmethod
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
        """Transition a note's index status (e.g. ``indexing`` → ``indexed``). On success the
        re-indexer sets ``indexed_hash = content_hash``; on failure it records ``error``."""

    # -- re-index queue -----------------------------------------------------

    @abstractmethod
    async def next_reindex_batch(self, *, limit: int) -> Sequence[ReindexJob]:
        """Claim up to ``limit`` pending re-index jobs for processing. Implementations claim
        atomically so concurrent re-indexers do not double-process the same note."""

    @abstractmethod
    async def complete_reindex(self, note_id: str, content_hash: str) -> None:
        """Remove the re-index job for ``(note_id, content_hash)`` once indexing succeeded."""

    # -- reconciliation support --------------------------------------------

    @abstractmethod
    async def tombstone(self, note_id: str, *, now: datetime | None = None) -> None:
        """Mark a note deleted: set ``index_status=tombstone`` and ``deleted_at``. The caller
        then purges the note's vectors. The row is retained for audit until reconciled."""

    # -- keyword / BM25 / FTS search (the lexical retrieval leg) -----------

    @abstractmethod
    async def keyword_search(
        self, query: str, *, filters: RetrievalFilter | None = None, limit: int = 20
    ) -> Sequence[SearchResult]:
        """Full-text/BM25 search over note bodies within the metadata pre-filter scope.

        This is the lexical leg of hybrid retrieval; it recovers exact-term matches that
        dense vectors paraphrase away. Every result carries provenance.
        """


# ---------------------------------------------------------------------------
# VectorIndex — derived semantic index
# ---------------------------------------------------------------------------


class VectorIndex(ABC):
    """Derived semantic index: stores embedded chunks and answers dense similarity queries.

    Never the source of truth — 100% regenerable from the markdown tree. All mutations are
    keyed by ``note_id`` and must be idempotent so the re-index path is crash-safe: upserting
    a note replaces *all* of its chunks atomically (delete-then-insert by ``note_id``).
    """

    # -- lifecycle ----------------------------------------------------------

    @abstractmethod
    async def initialize(self) -> None:
        """Create the collection/table sized to :attr:`embedding_dim`. Idempotent."""

    @abstractmethod
    async def close(self) -> None:
        """Release all resources."""

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of vectors this index stores. Must match the active embedder; a
        mismatch is a configuration error that forces a full rebuild."""

    # -- mutations (idempotent, keyed by note_id) --------------------------

    @abstractmethod
    async def upsert_note_chunks(self, note_id: str, chunks: Sequence[EmbeddedChunk]) -> None:
        """Replace ALL chunks for ``note_id`` with ``chunks`` atomically.

        Replace-by-note (not append) keeps the index consistent with the note's current body
        and makes re-index retries idempotent after a crash mid-write.
        """

    @abstractmethod
    async def delete_note(self, note_id: str) -> None:
        """Remove all chunks for ``note_id``. Idempotent (a no-op if already absent)."""

    @abstractmethod
    async def clear(self) -> None:
        """Drop all vectors. Used by a full rebuild from markdown."""

    # -- query (the dense retrieval leg) -----------------------------------

    @abstractmethod
    async def search(
        self,
        query_vector: Sequence[float],
        *,
        note_ids: Collection[str] | None = None,
        filters: RetrievalFilter | None = None,
        limit: int = 20,
    ) -> Sequence[ScoredChunk]:
        """Dense top-``limit`` similarity search, optionally restricted to an allowlist.

        **Scope filtering (Option A):** the vector index does NOT store or enforce
        case/project/chat/tags/type/date scope — that would create a *second* source of scope
        truth (drift, and a cross-tenant leakage risk). Instead the caller (WS3 retrieval)
        resolves a :class:`~terra.core.models.RetrievalFilter` into the set of allowed note ids
        via the :class:`MetadataStore`, then passes them as ``note_ids``; the index restricts
        KNN to that allowlist. **The relational pre-filter is authoritative.**

        ``filters`` is retained for forward-compatibility (e.g. an index that can cheaply
        narrow by a denormalized field) but MUST NOT be relied on for tenancy/scope isolation;
        when both are given, ``note_ids`` is the binding constraint. Results carry provenance.
        """

    # -- introspection ------------------------------------------------------

    @abstractmethod
    async def count(self) -> int:
        """Total number of chunks currently indexed (for reconciliation/health checks)."""


__all__ = [
    "ConcurrencyError",
    "LockHeldError",
    "LockLostError",
    "MetadataStore",
    "MetadataTransaction",
    "NoteNotFoundError",
    "StoreError",
    "TerraError",
    "VectorIndex",
]
