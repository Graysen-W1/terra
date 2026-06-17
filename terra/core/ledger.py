"""Consistency-ledger domain logic, shared by the write path and reconciliation.

The ledger itself is persisted by a :class:`~terra.core.interfaces.MetadataStore`; this
module holds the *backend-independent* rules about ledger rows: how to build one from a note,
and the single definition of "is this note's index current?". Keeping these here (rather than
duplicating them in ``write_path`` and ``reconcile``) is the DRY guard for the one invariant
the whole system rests on.

See :doc:`consistency-spec` for the protocol these helpers implement.
"""

from __future__ import annotations

from terra.core.models import IndexStatus, LedgerEntry, Note, NoteLocation


def is_index_current(entry: LedgerEntry) -> bool:
    """Return ``True`` iff the vector index is up to date with the markdown truth.

    The **currency invariant** (consistency-spec §1): a note is current only when it is
    ``INDEXED`` *and* the hash the index was built for matches the hash last committed to
    markdown. Any other state means a re-index is owed.
    """
    return entry.index_status is IndexStatus.indexed and entry.indexed_hash == entry.content_hash


def needs_reindex(
    entry: LedgerEntry, *, embedder_model: str | None, embedder_dim: int | None
) -> bool:
    """Return ``True`` if ``entry`` must be (re-)indexed.

    A note needs indexing when it is not current, or when the active embedder differs from the
    one its vectors were built with — a change of embedder model/dimension invalidates every
    existing vector, so it forces a full re-index (consistency-spec §1, §4).
    """
    if entry.index_status in (IndexStatus.pending, IndexStatus.stale, IndexStatus.failed):
        return True
    if not is_index_current(entry):
        return True
    if embedder_model is not None and entry.embedder_model != embedder_model:
        return True
    if embedder_dim is not None and entry.embedder_dim != embedder_dim:
        return True
    return False


def build_pending_entry(
    note: Note,
    location: NoteLocation,
    *,
    git_rev: str | None = None,
    version: int = 1,
    previous: LedgerEntry | None = None,
) -> LedgerEntry:
    """Build the ledger row for a freshly written note (``index_status = pending``).

    The new row carries the note's current ``content_hash`` and a bumped ``version`` for the
    optimistic-concurrency check. Index-related fields (``indexed_hash``, ``embedder_*``,
    ``indexed_at``) are deliberately reset/carried so a body change always re-opens the
    indexing obligation. ``created_at`` is preserved from ``previous`` when updating.
    """
    return LedgerEntry(
        note_id=note.id,
        location=location,
        content_hash=note.content_hash,
        index_status=IndexStatus.pending,
        indexed_hash=None,
        version=version,
        embedder_model=previous.embedder_model if previous else None,
        embedder_dim=previous.embedder_dim if previous else None,
        git_rev=git_rev,
        created_at=previous.created_at if previous else note.created,
        updated_at=note.updated,
        indexed_at=None,
    )


def next_version(previous: LedgerEntry | None) -> int:
    """Return the version a new write should claim (previous.version + 1, or 1 for a new note)."""
    return (previous.version + 1) if previous else 1


__all__ = [
    "build_pending_entry",
    "is_index_current",
    "needs_reindex",
    "next_version",
]
