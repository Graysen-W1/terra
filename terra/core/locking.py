"""Single-writer-per-note locking — the concurrency primitive of the write path.

Concurrency is resolved by an **advisory lease** held in the relational tier (never by a git
merge). The actual lease mechanics live in the :class:`~terra.core.interfaces.MetadataStore`
(``pg_try_advisory_xact_lock`` + a lease row on Postgres; ``BEGIN IMMEDIATE`` + WAL on
SQLite); this module provides the ergonomic, backend-independent guard the write path uses to
make "hold the lock for exactly this critical section, always release it" impossible to get
wrong.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from terra.core.interfaces import LockLostError, MetadataStore
from terra.core.models import NoteLock

DEFAULT_LOCK_TTL_SECONDS = 30.0
"""Default lease window. Long enough for a write + index enqueue, short enough that a crashed
writer's note becomes reclaimable promptly (consistency-spec §2)."""


@asynccontextmanager
async def note_write_lock(
    store: MetadataStore,
    note_id: str,
    owner: str,
    *,
    ttl_seconds: float = DEFAULT_LOCK_TTL_SECONDS,
) -> AsyncIterator[NoteLock]:
    """Hold the single-writer lease for ``note_id`` for the duration of the ``async with`` block.

    Acquires on entry (raising :class:`~terra.core.interfaces.LockHeldError` if another live
    owner holds it) and *always* releases on exit, even if the body raises. A
    :class:`~terra.core.interfaces.LockLostError` on release (the lease expired and was
    reclaimed mid-write) is suppressed — the lease is already gone, and reconciliation will
    have handled the note; re-raising would mask the original error from the body.

    Usage::

        async with note_write_lock(store, note.id, owner="agent-7") as lock:
            ...  # atomic md write + ledger txn happen here, under the lock
    """
    lock = await store.acquire_lock(note_id, owner, ttl_seconds=ttl_seconds)
    try:
        yield lock
    finally:
        try:
            await store.release_lock(lock)
        except LockLostError:
            # The lease already expired/was reclaimed; nothing to release. Do not mask a
            # potential in-body exception with this benign condition.
            pass


__all__ = ["DEFAULT_LOCK_TTL_SECONDS", "note_write_lock"]
