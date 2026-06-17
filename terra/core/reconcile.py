"""Reconciliation — the job that detects and repairs drift between the three tiers.

Markdown always wins. On startup and periodically, the reconciler walks the consistency
ledger and the markdown tree and repairs every divergence (consistency-spec §4): a body that
changed under the ledger becomes ``STALE`` and is re-queued; a ledger row whose file vanished
is tombstoned and its vectors purged; a file with no ledger row is adopted; a stuck/half-done
index is re-queued; an embedder change re-stales everything. Its strongest guarantee is
:meth:`Reconciler.rebuild_index` — because the vector index is 100% derivable from markdown,
it can be dropped and rebuilt from disk, which is what makes "markdown is the only source of
truth" a recoverable promise rather than a slogan.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from terra.core import ledger
from terra.core.interfaces import MetadataStore, VectorIndex
from terra.core.layout import (
    CASES_DIR,
    InvalidSlugError,
    ParsedNotePath,
    parse_note_path,
)
from terra.core.models import (
    IndexStatus,
    LedgerEntry,
    Note,
    NoteLocation,
    compute_content_hash,
    utcnow,
)
from terra.core.notes import parse_note
from terra.core.write_path import TMP_SUFFIX, Indexer, resolve_note_path


class ReconcileReport(BaseModel):
    """A summary of what one reconciliation pass observed and repaired (for the proof report)."""

    scanned_ledger: int = 0
    scanned_files: int = 0
    adopted: int = 0  # markdown files that had no ledger row
    restaled: int = 0  # ledger rows whose index was behind the markdown truth
    tombstoned: int = 0  # ledger rows whose markdown file was gone
    purged_vectors: int = 0  # tombstoned notes whose vectors were (re)deleted
    swept_tmp: int = 0  # leftover *.tmp files from a crashed write
    reclaimed_locks: int = 0  # expired leases from crashed writers
    requeued: int = 0  # re-index jobs enqueued by this pass


class Reconciler:
    """Detects and repairs three-store drift; markdown is authoritative.

    ``indexer`` is only required for :meth:`rebuild_index` (the full disaster-recovery
    rebuild); ordinary :meth:`reconcile` merely re-queues work for the
    :class:`~terra.core.write_path.ReindexWorker`.
    """

    def __init__(
        self,
        store: MetadataStore,
        vector_index: VectorIndex,
        *,
        data_root: Path | str,
        indexer: Indexer | None = None,
        embedder_model: str | None = None,
        embedder_dim: int | None = None,
    ) -> None:
        self.store = store
        self.vector_index = vector_index
        self.data_root = Path(data_root)
        self.indexer = indexer
        self.embedder_model = embedder_model
        self.embedder_dim = embedder_dim

    # -- public API ---------------------------------------------------------

    async def reconcile(self) -> ReconcileReport:
        """Run one reconciliation pass and return what it repaired."""
        report = ReconcileReport()

        # Crashed writers first: reclaim their leases and sweep their temp files, so a note
        # they died mid-write on is reclaimable and has no torn artifact left behind.
        report.reclaimed_locks = len(await self.store.reclaim_expired_locks())
        report.swept_tmp = self._sweep_tmp()

        entries = await self.store.list_ledger_entries()
        report.scanned_ledger = len(entries)
        ledger_ids = {e.note_id for e in entries}

        for entry in entries:
            await self._reconcile_entry(entry, report)

        # Adopt any markdown file with no ledger row (e.g. crash between rename and ledger
        # commit, or a note dropped in by hand / restored from backup).
        for path, parsed in self._iter_note_files():
            report.scanned_files += 1
            note = self._safe_parse(path)
            if note is None or note.id in ledger_ids:
                continue
            await self._adopt(note, parsed, report)
            ledger_ids.add(note.id)

        return report

    async def rebuild_index(self) -> int:
        """Drop the entire vector index and rebuild it from the markdown tree.

        The disaster-recovery guarantee: the derived index is reconstructed solely from the
        source of truth. Requires an ``indexer``. Returns the number of notes indexed.
        """
        if self.indexer is None:
            raise ValueError("rebuild_index requires an indexer")
        await self.vector_index.clear()
        count = 0
        for path, _parsed in self._iter_note_files():
            note = self._safe_parse(path)
            if note is None:
                continue
            disk_hash = compute_content_hash(note.body)
            chunks = await self.indexer.chunk_and_embed(note)
            await self.vector_index.upsert_note_chunks(note.id, chunks)
            await self.store.set_index_status(
                note.id,
                IndexStatus.indexed,
                indexed_hash=disk_hash,
                embedder_model=self.embedder_model,
                embedder_dim=self.embedder_dim,
            )
            count += 1
        return count

    # -- per-entry repair ---------------------------------------------------

    async def _reconcile_entry(self, entry: LedgerEntry, report: ReconcileReport) -> None:
        if entry.index_status is IndexStatus.tombstone:
            # Ensure a tombstoned note's vectors are gone (idempotent), covering a crash
            # between tombstone and vector purge in the delete path.
            await self.vector_index.delete_note(entry.note_id)
            report.purged_vectors += 1
            return

        path = resolve_note_path(self.data_root, entry.location)
        if not path.exists():
            # Ledger row, no file: the markdown truth says this note is gone.
            await self.store.tombstone(entry.note_id)
            await self.vector_index.delete_note(entry.note_id)
            report.tombstoned += 1
            report.purged_vectors += 1
            return

        note = self._safe_parse(path)
        if note is None:
            return
        disk_hash = compute_content_hash(note.body)

        if disk_hash != entry.content_hash:
            # Markdown changed out from under the ledger (hand edit, restore). Markdown wins:
            # adopt the disk hash and re-index.
            await self._restale(entry, disk_hash, report)
            return

        stuck_indexing = entry.index_status is IndexStatus.indexing
        embedder_changed = (
            self.embedder_model is not None and entry.embedder_model != self.embedder_model
        ) or (self.embedder_dim is not None and entry.embedder_dim != self.embedder_dim)

        if stuck_indexing or embedder_changed or not ledger.is_index_current(entry):
            await self._restale(entry, entry.content_hash, report)

    async def _restale(
        self, entry: LedgerEntry, content_hash: str, report: ReconcileReport
    ) -> None:
        """Mark an entry ``STALE`` with ``content_hash`` and re-queue it for indexing."""
        new_entry = entry.model_copy(
            update={
                "content_hash": content_hash,
                "index_status": IndexStatus.stale,
                "version": entry.version + 1,
                "updated_at": utcnow(),
            }
        )
        async with self.store.transaction() as tx:
            await tx.upsert_ledger_entry(new_entry)
            await tx.enqueue_reindex(entry.note_id, content_hash)
        report.restaled += 1
        report.requeued += 1

    async def _adopt(self, note: Note, parsed: ParsedNotePath, report: ReconcileReport) -> None:
        """Create a ledger row for an orphan markdown file and queue it for indexing."""
        disk_hash = compute_content_hash(note.body)
        location = NoteLocation(
            case=parsed.location.case,
            project=parsed.location.project,
            chat=parsed.location.chat,
            note_id=note.id,
            is_memory=parsed.is_memory,
        )
        entry = ledger.build_pending_entry(note, location, version=1)
        entry = entry.model_copy(update={"content_hash": disk_hash})
        async with self.store.transaction() as tx:
            await tx.record_location(location)
            await tx.upsert_ledger_entry(entry)
            await tx.enqueue_reindex(note.id, disk_hash)
        report.adopted += 1
        report.requeued += 1

    # -- filesystem helpers -------------------------------------------------

    def _sweep_tmp(self) -> int:
        """Delete leftover ``*.tmp`` files from crashed atomic writes. Returns the count."""
        cases = self.data_root / CASES_DIR
        if not cases.exists():
            return 0
        swept = 0
        for tmp in cases.rglob(f"*{TMP_SUFFIX}"):
            try:
                tmp.unlink()
                swept += 1
            except FileNotFoundError:
                pass
        return swept

    def _iter_note_files(self) -> Iterator[tuple[Path, ParsedNotePath]]:
        """Yield ``(path, coordinates)`` for every note on disk — chat notes AND per-chat
        ``memory/`` notes alike.

        Memory notes are mission-central (the distilled saved memories agents traverse), so
        they must be reconciled and restored by a full rebuild exactly like chat notes;
        ``parsed.is_memory`` distinguishes them downstream.
        """
        cases = self.data_root / CASES_DIR
        if not cases.exists():
            return
        for path in sorted(cases.rglob("*.md")):
            try:
                parsed = parse_note_path(self.data_root, path)
            except InvalidSlugError:
                continue  # not a recognizable note path; ignore
            yield path, parsed

    def _safe_parse(self, path: Path) -> Note | None:
        """Parse a note file, returning ``None`` if it vanished between listing and reading."""
        try:
            return parse_note(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None


__all__ = ["ReconcileReport", "Reconciler"]
