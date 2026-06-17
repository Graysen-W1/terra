"""The write path — the single, locked, crash-safe route by which memory enters Terra.

Every create/update/delete of a note goes through here; **no caller writes markdown, the
relational store, or the vector index directly** (consistency-spec §6). The protocol, in one
place:

1. acquire the single-writer lease for the note (else reject);
2. write the markdown file atomically (temp in the same dir → ``fsync`` → ``rename`` →
   ``fsync`` the dir) — markdown is the source of truth;
3. record the committed write in git (audit trail; ahead-of-ledger is safe);
4. in **one relational transaction** (the durability boundary): upsert metadata + the ledger
   row (new ``content_hash``, ``index_status=PENDING``, bumped ``version``) and stage the
   re-index;
5. release the lease. The re-index runs asynchronously afterwards.

The ordering guarantees that a crash leaves at worst a ``PENDING``/``STALE`` note (rebuildable
from markdown), never a vector hit pointing at a note that was never durable. See
:doc:`consistency-spec`.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from terra.core import ledger
from terra.core.interfaces import MetadataStore, VectorIndex
from terra.core.layout import memory_note_path, path_for_note_location
from terra.core.locking import DEFAULT_LOCK_TTL_SECONDS, note_write_lock
from terra.core.models import EmbeddedChunk, IndexStatus, LedgerEntry, Note, NoteLocation
from terra.core.notes import parse_note, serialize_note


def resolve_note_path(data_root: Path | str, location: NoteLocation) -> Path:
    """Resolve a :class:`NoteLocation` to its absolute, slug-validated markdown path.

    Branches on ``is_memory`` so per-chat *distilled memory* notes land under the chat's
    ``memory/`` subfolder (via WS2's ``memory_note_path``), while ordinary notes resolve via
    ``path_for_note_location``. Both the write path and reconciliation route every path
    lookup through here, so memory notes are first-class everywhere — writable through the
    write path and restorable by a full rebuild from markdown.
    """
    if location.is_memory:
        return memory_note_path(data_root, location, location.note_id)
    return path_for_note_location(data_root, location)

# ---------------------------------------------------------------------------
# Injected collaborators (kept as Protocols so the core never imports WS3/WS6 code)
# ---------------------------------------------------------------------------


class Indexer(Protocol):
    """Turns a note into embedded chunks. Implemented by WS3 (structure-aware chunking + the
    ONNX embedder); the write path only needs this narrow surface."""

    async def chunk_and_embed(self, note: Note) -> Sequence[EmbeddedChunk]: ...


class Committer(Protocol):
    """Records a committed write in git and returns the new revision (the audit pointer).

    Optional: when absent the write is still fully durable (markdown + ledger); git is the
    audit trail, never the durability or concurrency primitive."""

    async def commit(self, rel_path: str, message: str) -> str | None: ...


# ---------------------------------------------------------------------------
# Atomic markdown write (crash-safe, POSIX)
# ---------------------------------------------------------------------------

TMP_SUFFIX = ".tmp"
"""Suffix for the in-place temp file. Reconciliation sweeps leftover ``*.tmp`` on startup."""


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically and durably (the crash-safe primitive).

    Temp file in the **same directory** (so ``rename`` stays within one filesystem and is
    atomic), ``fsync`` the temp, ``os.replace`` over the target (atomic, overwrites), then
    ``fsync`` the directory so the rename itself survives a crash. A reader therefore only
    ever observes the complete old file or the complete new file — never a torn write.

    Shared by the markdown write path and by binary/asset preservation (WS9 ``store_binary``):
    ingested originals are written with this same machinery so they are equally crash-safe,
    while their *indexable* record is a ``document`` note written through :meth:`WritePath.write_note`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + TMP_SUFFIX)
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically and durably (UTF-8, LF line endings).

    Thin wrapper over :func:`atomic_write_bytes`; encodes as UTF-8 with LF so the on-disk
    bytes (and thus the content hash on re-read) stay canonical and deterministic.
    """
    atomic_write_bytes(path, text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------


class WritePath:
    """Orchestrates the locked, atomic, single-transaction write protocol.

    Inject the operational store and the vector index (behind their interfaces), the data
    root (where the markdown tree lives), and optionally a git committer and the active
    embedder identity (stamped into the ledger so an embedder change forces re-index).
    """

    def __init__(
        self,
        store: MetadataStore,
        vector_index: VectorIndex,
        *,
        data_root: Path | str,
        committer: Committer | None = None,
        lock_ttl_seconds: float = DEFAULT_LOCK_TTL_SECONDS,
    ) -> None:
        self.store = store
        self.vector_index = vector_index
        self.data_root = Path(data_root)
        self.committer = committer
        self.lock_ttl_seconds = lock_ttl_seconds

    async def write_note(self, note: Note, location: NoteLocation, *, owner: str) -> LedgerEntry:
        """Create or update ``note`` at ``location`` under the single-writer lease.

        Returns the persisted ledger entry (status ``PENDING``; a re-index is enqueued).
        Raises :class:`~terra.core.interfaces.LockHeldError` if another live writer holds the
        note, or :class:`~terra.core.interfaces.ConcurrencyError` on a version conflict.
        """
        if not note.hash_matches():  # defensive: never persist a note whose hash lies
            raise ValueError(f"note {note.id} content_hash does not match its body")

        path = resolve_note_path(self.data_root, location)
        async with note_write_lock(self.store, note.id, owner, ttl_seconds=self.lock_ttl_seconds):
            previous = await self.store.get_ledger_entry(note.id)

            # (2) markdown is the source of truth: write it atomically FIRST.
            atomic_write_text(path, serialize_note(note))

            # (3) audit trail (best-effort; never blocks durability of the write).
            git_rev = None
            if self.committer is not None:
                git_rev = await self.committer.commit(
                    location.relpath, f"terra: write note {note.id}"
                )

            # (4) durability boundary: metadata + ledger in ONE transaction, re-index staged.
            entry = ledger.build_pending_entry(
                note,
                location,
                git_rev=git_rev,
                version=ledger.next_version(previous),
                previous=previous,
            )
            async with self.store.transaction() as tx:
                await tx.record_location(location)
                persisted = await tx.upsert_ledger_entry(entry)
                await tx.enqueue_reindex(note.id, note.content_hash)
            return persisted

    async def delete_note(self, note_id: str, location: NoteLocation, *, owner: str) -> None:
        """Delete a note: remove the markdown file, tombstone the ledger row, purge its vectors.

        Order makes every crash point reconcilable: if we die after removing the file but
        before tombstoning, reconciliation sees a ledger row with no file and tombstones it;
        if we die after tombstoning but before purging vectors, reconciliation purges the
        vectors of tombstoned notes. Vector deletion is idempotent.
        """
        path = resolve_note_path(self.data_root, location)
        async with note_write_lock(self.store, note_id, owner, ttl_seconds=self.lock_ttl_seconds):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass  # already gone; tombstone + purge are still safe/idempotent
            await self.store.tombstone(note_id)
            await self.vector_index.delete_note(note_id)
            if self.committer is not None:
                await self.committer.commit(location.relpath, f"terra: delete note {note_id}")


# ---------------------------------------------------------------------------
# Asynchronous re-indexer (drains the queue staged by the write path)
# ---------------------------------------------------------------------------


class ReindexWorker:
    """Brings the derived vector index up to date with the markdown truth, one job at a time.

    Idempotent and crash-safe: it re-reads each note **from disk** (the source of truth),
    skips jobs superseded by a newer write, and replaces a note's chunks wholesale via
    ``upsert_note_chunks``, so a retry after a mid-index crash converges with no duplicates.
    """

    def __init__(
        self,
        store: MetadataStore,
        vector_index: VectorIndex,
        indexer: Indexer,
        *,
        data_root: Path | str,
        embedder_model: str | None = None,
        embedder_dim: int | None = None,
    ) -> None:
        self.store = store
        self.vector_index = vector_index
        self.indexer = indexer
        self.data_root = Path(data_root)
        self.embedder_model = embedder_model
        self.embedder_dim = embedder_dim

    async def run_once(self, *, limit: int = 32) -> int:
        """Process up to ``limit`` queued re-index jobs. Returns the number successfully indexed."""
        jobs = await self.store.next_reindex_batch(limit=limit)
        indexed = 0
        for job in jobs:
            if await self._process(job.note_id, job.content_hash):
                indexed += 1
        return indexed

    async def drain(self, *, batch: int = 32, max_batches: int = 1000) -> int:
        """Process jobs until the queue is empty (bounded by ``max_batches`` as a safety stop)."""
        total = 0
        for _ in range(max_batches):
            n = await self.run_once(limit=batch)
            total += n
            remaining = await self.store.next_reindex_batch(limit=1)
            if not remaining:
                break
        return total

    async def _process(self, note_id: str, content_hash: str) -> bool:
        entry = await self.store.get_ledger_entry(note_id)
        if entry is None or entry.index_status is IndexStatus.tombstone:
            await self.store.complete_reindex(note_id, content_hash)  # nothing to index
            return False

        path = resolve_note_path(self.data_root, entry.location)
        try:
            note = parse_note(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            # File vanished under us; leave the ledger row for reconciliation to tombstone.
            await self.store.complete_reindex(note_id, content_hash)
            return False

        if note.content_hash != content_hash:
            # A newer write superseded this job; its own job will index the current body.
            await self.store.complete_reindex(note_id, content_hash)
            return False

        await self.store.set_index_status(note_id, IndexStatus.indexing)
        try:
            chunks = await self.indexer.chunk_and_embed(note)
            await self.vector_index.upsert_note_chunks(note_id, chunks)
        except Exception as exc:  # explicit: record the failure, keep the job for retry
            await self.store.set_index_status(note_id, IndexStatus.failed, error=repr(exc))
            return False

        await self.store.set_index_status(
            note_id,
            IndexStatus.indexed,
            indexed_hash=note.content_hash,
            embedder_model=self.embedder_model,
            embedder_dim=self.embedder_dim,
        )
        await self.store.complete_reindex(note_id, content_hash)
        return True


__all__ = [
    "Committer",
    "Indexer",
    "ReindexWorker",
    "TMP_SUFFIX",
    "WritePath",
    "atomic_write_bytes",
    "atomic_write_text",
    "resolve_note_path",
]
