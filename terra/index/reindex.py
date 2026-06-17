"""The re-index pipeline — rebuild the derived vector index from the markdown truth.

The vector index is **never** the source of truth; it is a derived, rebuildable shadow
of the markdown notes. This module is the single path that (re)builds it:

    markdown note  →  structure-aware chunks  →  embeddings  →  VectorIndex.upsert
                                                              →  ledger: indexed

It is driven by the consistency ledger and the re-index queue owned by the
:class:`~terra.core.interfaces.MetadataStore` (WS1). The write path commits the markdown
file + ledger row (``index_status=pending``) in one transaction and *then* enqueues a
re-index job; this module consumes that queue. Because the ledger — not this pipeline — is
the durability boundary, a crash mid-reindex can at worst leave a note ``pending``/``stale``
or ``failed``; it can never leave a vector hit pointing at a note that was never durable.

Idempotency is load-bearing: :meth:`Reindexer.reindex_note` replaces *all* of a note's
chunks (``upsert_note_chunks`` is delete-then-insert by ``note_id``), so re-running a job
after a crash converges rather than duplicating. ``rebuild_all`` regenerates the entire
index from scratch — the proof that markdown is authoritative and the index disposable.

The one thing this module needs that the storage interfaces do not provide is a way to read
a note's current body from the markdown tree; that is injected as a :class:`NoteLoader`
(implemented by WS1/WS2, which own the on-disk layout). This module never reads or writes
the filesystem directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from terra.core.interfaces import MetadataStore, VectorIndex
from terra.core.models import (
    EmbeddedChunk,
    IndexStatus,
    Note,
)
from terra.index.chunking import DEFAULT_MAX_CHARS, DEFAULT_OVERLAP_CHARS, chunk_markdown
from terra.index.embedder import Embedder

# Default number of queued re-index jobs claimed per :meth:`Reindexer.run_once`.
DEFAULT_REINDEX_BATCH = 32


@runtime_checkable
class NoteLoader(Protocol):
    """Reads a note's current state from the markdown source of truth.

    The seam between the index tier and the markdown/layout tier (WS1/WS2). The index
    tier must never touch the filesystem directly, so reading a note's body is delegated
    here. Implementations return the canonical :class:`~terra.core.models.Note` (whose
    ``content_hash`` reflects the bytes on disk) or ``None`` if the note no longer exists.
    """

    async def load_note(self, note_id: str) -> Note | None:
        """Return the note as it currently exists on disk, or ``None`` if absent."""
        ...


@dataclass(frozen=True)
class ReindexResult:
    """Outcome of re-indexing a single note."""

    note_id: str
    status: IndexStatus
    chunks: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is IndexStatus.indexed


@dataclass
class ReindexBatchSummary:
    """Aggregate outcome of a batch / full rebuild."""

    results: list[ReindexResult] = field(default_factory=list)

    @property
    def processed(self) -> int:
        return len(self.results)

    @property
    def indexed(self) -> int:
        return sum(1 for r in self.results if r.status is IndexStatus.indexed)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status is IndexStatus.failed)


class Reindexer:
    """Brings the vector index up to date with the markdown truth, one note at a time.

    Storage-agnostic: depends only on the abstract :class:`VectorIndex`,
    :class:`MetadataStore`, an :class:`~terra.index.embedder.Embedder`, and a
    :class:`NoteLoader`. The same reindexer serves the embedded desktop build and the
    Postgres+Qdrant server build.
    """

    def __init__(
        self,
        vector_index: VectorIndex,
        metadata_store: MetadataStore,
        embedder: Embedder,
        note_loader: NoteLoader,
        *,
        chunk_max_chars: int = DEFAULT_MAX_CHARS,
        chunk_overlap: int = DEFAULT_OVERLAP_CHARS,
    ) -> None:
        self._index = vector_index
        self._store = metadata_store
        self._embedder = embedder
        self._loader = note_loader
        self._chunk_max_chars = chunk_max_chars
        self._chunk_overlap = chunk_overlap

    def _assert_dim(self) -> None:
        if self._embedder.dim != self._index.embedding_dim:
            # A misconfiguration, not a per-note failure: refuse loudly so we never write
            # mismatched-width vectors that would silently corrupt similarity.
            raise ValueError(
                f"embedder dim {self._embedder.dim} != index dim {self._index.embedding_dim}; "
                "rebuild the index for the active embedder"
            )

    async def reindex_note(self, note_id: str) -> ReindexResult:
        """Re-index one note: chunk → embed → upsert → mark ``indexed``.

        Reads the *current* note from disk (markdown wins), so a note whose body advanced
        since the job was enqueued is indexed at its latest content and ``indexed_hash`` is
        set to that latest hash. Replaces all prior chunks for the note (idempotent).

        On any failure the note is transitioned to ``failed`` with the error recorded in the
        ledger (no silent failure) and a ``failed`` result returned — the batch continues.

        Raises:
            ValueError: only for a true misconfiguration (embedder/index dim mismatch),
                which must stop the run rather than be swallowed per note.
        """
        self._assert_dim()
        await self._store.set_index_status(note_id, IndexStatus.indexing)

        note = await self._loader.load_note(note_id)
        if note is None:
            # Ledger row is live but the markdown is gone: drift. Surface it as failed;
            # deletion/tombstoning is reconciliation's job (it also purges vectors).
            message = "note markdown not found on disk"
            await self._store.set_index_status(note_id, IndexStatus.failed, error=message)
            return ReindexResult(note_id, IndexStatus.failed, error=message)

        try:
            chunks = chunk_markdown(
                note.body,
                note_id=note_id,
                max_chars=self._chunk_max_chars,
                overlap=self._chunk_overlap,
            )
            vectors = self._embedder.embed_documents([c.text for c in chunks])
            embedded = [
                EmbeddedChunk(chunk=chunk, vector=vector)
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
            await self._index.upsert_note_chunks(note_id, embedded)
            await self._store.set_index_status(
                note_id,
                IndexStatus.indexed,
                indexed_hash=note.content_hash,
                embedder_model=self._embedder.model_id,
                embedder_dim=self._embedder.dim,
            )
        except Exception as exc:  # noqa: BLE001 — record any failure in the ledger, never swallow
            message = f"{type(exc).__name__}: {exc}"
            await self._store.set_index_status(note_id, IndexStatus.failed, error=message)
            return ReindexResult(note_id, IndexStatus.failed, error=message)

        return ReindexResult(note_id, IndexStatus.indexed, chunks=len(embedded))

    async def run_once(self, *, batch_limit: int = DEFAULT_REINDEX_BATCH) -> ReindexBatchSummary:
        """Claim and process up to ``batch_limit`` queued re-index jobs.

        A job is only removed from the queue once its note indexed successfully, so a
        crashed/failed note stays claimable for retry.
        """
        if batch_limit < 1:
            raise ValueError("batch_limit must be >= 1")
        jobs = await self._store.next_reindex_batch(limit=batch_limit)
        summary = ReindexBatchSummary()
        for job in jobs:
            result = await self.reindex_note(job.note_id)
            if result.ok:
                await self._store.complete_reindex(job.note_id, job.content_hash)
            summary.results.append(result)
        return summary

    async def rebuild_all(self) -> ReindexBatchSummary:
        """Regenerate the entire vector index from the markdown tree.

        Clears the index, then re-indexes every non-tombstoned note in the ledger. This is
        the operational proof that the index tier is disposable and fully rebuildable from
        markdown — used for embedder swaps, dimension changes, or recovery from a corrupt
        index.
        """
        self._assert_dim()
        await self._index.clear()
        entries = await self._store.list_ledger_entries()
        summary = ReindexBatchSummary()
        for entry in entries:
            if entry.index_status is IndexStatus.tombstone:
                continue
            summary.results.append(await self.reindex_note(entry.note_id))
        return summary


__all__: Sequence[str] = [
    "DEFAULT_REINDEX_BATCH",
    "NoteLoader",
    "ReindexBatchSummary",
    "ReindexResult",
    "Reindexer",
]
