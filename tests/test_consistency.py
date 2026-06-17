"""Deterministic tests for the three-store write-consistency protocol (WS1).

These exercise each invariant and crash edge-case from ``docs/consistency-spec.md`` in a
controlled way (simulating the crash at a precise step), complementing the stochastic
``tests/harness/concurrency_harness.py`` which fires real ``SIGKILL`` signals. Together they
constitute the consistency proof.

Tests are plain ``def`` functions that drive async code via ``anyio.run`` so they need no
pytest-asyncio plugin.
"""

from __future__ import annotations

import pathlib
import sys

import anyio
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from terra.core import ledger  # noqa: E402
from terra.core.interfaces import ConcurrencyError, LockHeldError  # noqa: E402
from terra.core.layout import path_for_note_location  # noqa: E402
from terra.core.models import IndexStatus, Note, NoteLocation, NoteType  # noqa: E402
from terra.core.notes import parse_note, serialize_note  # noqa: E402
from terra.core.reconcile import Reconciler  # noqa: E402
from terra.core.write_path import ReindexWorker, WritePath, atomic_write_text  # noqa: E402
from tests.harness import DeterministicIndexer, FileVectorIndex, ReferenceSqliteStore  # noqa: E402

OWNER = "test-writer"


class Env:
    """A fully wired write path + reindex worker + reconciler over a temp data root."""

    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.indexer = DeterministicIndexer(dim=16)
        self.store = ReferenceSqliteStore(root / "ops.db")
        self.vector = FileVectorIndex(root / "vectors", dim=self.indexer.embedding_dim)
        self.writer = WritePath(self.store, self.vector, data_root=root)
        self.worker = ReindexWorker(
            self.store,
            self.vector,
            self.indexer,
            data_root=root,
            embedder_model=self.indexer.model,
            embedder_dim=self.indexer.embedding_dim,
        )
        self.reconciler = Reconciler(
            self.store,
            self.vector,
            data_root=root,
            indexer=self.indexer,
            embedder_model=self.indexer.model,
            embedder_dim=self.indexer.embedding_dim,
        )

    async def setup(self) -> "Env":
        await self.store.initialize()
        await self.vector.initialize()
        return self

    async def close(self) -> None:
        await self.store.close()


def _note(body: str, type_: NoteType = NoteType.memory) -> Note:
    return Note.create(body=body, type=type_, tags=["t"])


def _loc(note: Note, *, case="c1", project="p1", chat="ch1", is_memory=False) -> NoteLocation:
    return NoteLocation(
        case=case, project=project, chat=chat, note_id=note.id, is_memory=is_memory
    )


def _assert_no_corruption(env: Env) -> None:
    """Every markdown file parses and its body matches its recorded hash."""
    cases = env.root / "cases"
    for path in cases.rglob("*.md"):
        note = parse_note(path.read_text(encoding="utf-8"))
        assert note.hash_matches(), f"corrupt note on disk: {path}"


# --------------------------------------------------------------------------- #
# Happy path
# --------------------------------------------------------------------------- #


def test_write_then_index_makes_note_current(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("# Title\n\nFirst para.\n\nSecond para.")
        entry = await env.writer.write_note(note, _loc(note), owner=OWNER)
        assert entry.index_status is IndexStatus.pending
        assert entry.version == 1

        n = await env.worker.drain()
        assert n == 1
        entry = await env.store.get_ledger_entry(note.id)
        assert ledger.is_index_current(entry)
        assert entry.indexed_hash == note.content_hash
        assert entry.embedder_model == env.indexer.model
        # Three blank-line-separated blocks (heading, para, para) -> three chunks.
        assert await env.vector.count() == 3
        _assert_no_corruption(env)
        await env.close()

    anyio.run(scenario)


def test_update_bumps_version_and_restales(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("v1 body")
        loc = _loc(note)
        await env.writer.write_note(note, loc, owner=OWNER)
        await env.worker.drain()

        edited = note.with_body("v2 body, longer")
        entry = await env.writer.write_note(edited, loc, owner=OWNER)
        assert entry.version == 2
        assert entry.index_status is IndexStatus.pending  # re-opened for indexing
        await env.worker.drain()
        entry = await env.store.get_ledger_entry(note.id)
        assert ledger.is_index_current(entry)
        assert entry.content_hash == edited.content_hash
        await env.close()

    anyio.run(scenario)


# --------------------------------------------------------------------------- #
# Locking & concurrency
# --------------------------------------------------------------------------- #


def test_second_writer_is_locked_out(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        await env.store.acquire_lock("note-x", "agent-A", ttl_seconds=60)
        with pytest.raises(LockHeldError):
            await env.store.acquire_lock("note-x", "agent-B", ttl_seconds=60)
        # Same owner may re-acquire (idempotent re-entry); this rotates the token, so the
        # returned lock is the one that can release.
        relock = await env.store.acquire_lock("note-x", "agent-A", ttl_seconds=60)
        await env.store.release_lock(relock)
        await env.close()

    anyio.run(scenario)


def test_expired_lease_is_reclaimable(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        await env.store.acquire_lock("note-y", "crashed-agent", ttl_seconds=-1)  # already expired
        reclaimed = await env.store.reclaim_expired_locks()
        assert "note-y" in reclaimed
        # Now a new writer can take it.
        await env.store.acquire_lock("note-y", "fresh-agent", ttl_seconds=60)
        await env.close()

    anyio.run(scenario)


def test_optimistic_concurrency_rejects_lost_update(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("body")
        loc = _loc(note)
        await env.writer.write_note(note, loc, owner=OWNER)  # version 1 persisted

        # Simulate a writer that bypassed the lock and tries to commit a stale version.
        stale = ledger.build_pending_entry(note, loc, version=1)
        with pytest.raises(ConcurrencyError):
            async with env.store.transaction() as tx:
                await tx.upsert_ledger_entry(stale)
        await env.close()

    anyio.run(scenario)


# --------------------------------------------------------------------------- #
# Crash edge cases (consistency-spec §5)
# --------------------------------------------------------------------------- #


def test_crash_between_rename_and_ledger_commit_is_adopted(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("orphan body\n\nmore")
        loc = _loc(note)
        # Simulate: atomic md write succeeded, then the process died before the ledger txn.
        atomic_write_text(path_for_note_location(tmp_path, loc), serialize_note(note))
        assert await env.store.get_ledger_entry(note.id) is None

        report = await env.reconciler.reconcile()
        assert report.adopted == 1
        entry = await env.store.get_ledger_entry(note.id)
        assert entry is not None and entry.index_status is IndexStatus.pending

        await env.worker.drain()
        entry = await env.store.get_ledger_entry(note.id)
        assert ledger.is_index_current(entry)
        _assert_no_corruption(env)
        await env.close()

    anyio.run(scenario)


def test_reindex_is_idempotent_after_midwrite_crash(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("a\n\nb\n\nc")  # three chunks
        loc = _loc(note)
        await env.writer.write_note(note, loc, owner=OWNER)
        await env.worker.drain()
        count_after_first = await env.vector.count()
        assert count_after_first == 3

        # Simulate a crash that left the job un-completed: re-enqueue the same job and drain
        # again. Because upsert replaces all chunks by note_id, the count must not grow.
        async with env.store.transaction() as tx:
            await tx.enqueue_reindex(note.id, note.content_hash)
        await env.worker.drain()
        assert await env.vector.count() == count_after_first
        await env.close()

    anyio.run(scenario)


def test_reconcile_sweeps_leftover_tmp(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("body")
        loc = _loc(note)
        path = path_for_note_location(tmp_path, loc)
        path.parent.mkdir(parents=True, exist_ok=True)
        leftover = path.with_name(path.name + ".tmp")
        leftover.write_text("half-written", encoding="utf-8")

        report = await env.reconciler.reconcile()
        assert report.swept_tmp >= 1
        assert not leftover.exists()
        await env.close()

    anyio.run(scenario)


def test_handedit_body_is_detected_and_reindexed(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("original")
        loc = _loc(note)
        await env.writer.write_note(note, loc, owner=OWNER)
        await env.worker.drain()

        # A human edits the body on disk, behind Terra's back, and (sloppily) does not update
        # the ledger. Markdown is the truth: reconcile must detect and re-index it.
        edited = note.with_body("original, then edited by hand")
        atomic_write_text(path_for_note_location(tmp_path, loc), serialize_note(edited))

        report = await env.reconciler.reconcile()
        assert report.restaled == 1
        await env.worker.drain()
        entry = await env.store.get_ledger_entry(note.id)
        assert entry.content_hash == edited.content_hash
        assert ledger.is_index_current(entry)
        await env.close()

    anyio.run(scenario)


def test_delete_tombstones_and_purges_vectors(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("to be deleted\n\nsecond")
        loc = _loc(note)
        await env.writer.write_note(note, loc, owner=OWNER)
        await env.worker.drain()
        assert await env.vector.count() == 2

        await env.writer.delete_note(note.id, loc, owner=OWNER)
        entry = await env.store.get_ledger_entry(note.id)
        assert entry.index_status is IndexStatus.tombstone
        assert await env.vector.count() == 0
        assert not path_for_note_location(tmp_path, loc).exists()

        # Reconcile is idempotent over a tombstone.
        report = await env.reconciler.reconcile()
        assert report.purged_vectors >= 1
        await env.close()

    anyio.run(scenario)


def test_ledger_row_without_file_is_tombstoned(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("will vanish")
        loc = _loc(note)
        await env.writer.write_note(note, loc, owner=OWNER)
        await env.worker.drain()
        # The markdown file disappears (truth says: gone) but the ledger row remains.
        path_for_note_location(tmp_path, loc).unlink()

        report = await env.reconciler.reconcile()
        assert report.tombstoned == 1
        entry = await env.store.get_ledger_entry(note.id)
        assert entry.index_status is IndexStatus.tombstone
        await env.close()

    anyio.run(scenario)


# --------------------------------------------------------------------------- #
# Disaster recovery: the index is 100% rebuildable from markdown
# --------------------------------------------------------------------------- #


def test_full_rebuild_matches_incremental_index(tmp_path):
    async def scenario():
        env = await Env(tmp_path).setup()
        notes = [_note(f"note {i}\n\npara {i}a\n\npara {i}b") for i in range(5)]
        for note in notes:
            await env.writer.write_note(note, _loc(note), owner=OWNER)
        await env.worker.drain()
        incremental = env.vector.snapshot()

        # Nuke and rebuild the vector index purely from the markdown tree.
        await env.reconciler.rebuild_index()
        rebuilt = env.vector.snapshot()

        assert set(incremental) == set(rebuilt) == {n.id for n in notes}
        assert incremental == rebuilt, "rebuilt index diverges from markdown-derived index"
        _assert_no_corruption(env)
        await env.close()

    anyio.run(scenario)


# --------------------------------------------------------------------------- #
# Per-chat memory-folder notes are first-class (WS1-fix)
# --------------------------------------------------------------------------- #


def test_memory_note_roundtrips_through_write_path_and_rebuild(tmp_path):
    """A distilled `memory/` note must be writable via the write path, survive reconciliation
    without a false tombstone, and be restored by a full rebuild from markdown."""
    from terra.core.write_path import resolve_note_path

    async def scenario():
        env = await Env(tmp_path).setup()
        note = _note("# Distilled\n\nThe user prefers dark mode.")
        loc = _loc(note, is_memory=True)

        entry = await env.writer.write_note(note, loc, owner=OWNER)
        # It lands under the chat's memory/ subfolder, not the chat root.
        path = resolve_note_path(tmp_path, loc)
        assert path.exists()
        assert path.parent.name == "memory"
        assert "/memory/" in loc.relpath

        await env.worker.drain()
        entry = await env.store.get_ledger_entry(note.id)
        assert ledger.is_index_current(entry)
        assert entry.location.is_memory is True

        # Reconciliation must NOT tombstone a present memory note (path resolves correctly).
        report = await env.reconciler.reconcile()
        assert report.tombstoned == 0
        entry = await env.store.get_ledger_entry(note.id)
        assert entry.index_status is not IndexStatus.tombstone

        # Full rebuild from markdown restores the memory note's vectors.
        await env.reconciler.rebuild_index()
        assert note.id in env.vector.snapshot()
        _assert_no_corruption(env)
        await env.close()

    anyio.run(scenario)


def test_memory_and_chat_notes_coexist_in_rebuild(tmp_path):
    """A chat note and a memory note with distinct ids both round-trip and rebuild."""
    async def scenario():
        env = await Env(tmp_path).setup()
        chat_note = _note("chat body\n\npara")
        mem_note = _note("memory body\n\npara")
        await env.writer.write_note(chat_note, _loc(chat_note), owner=OWNER)
        await env.writer.write_note(mem_note, _loc(mem_note, is_memory=True), owner=OWNER)
        await env.worker.drain()

        incremental = env.vector.snapshot()
        await env.reconciler.rebuild_index()
        rebuilt = env.vector.snapshot()
        assert set(incremental) == set(rebuilt) == {chat_note.id, mem_note.id}
        assert incremental == rebuilt
        await env.close()

    anyio.run(scenario)


# --------------------------------------------------------------------------- #
# Git audit trail: Provenance.git_rev is populated by GitCommitter (DoD moat)
# --------------------------------------------------------------------------- #


def test_git_committer_records_git_rev(tmp_path):
    """A write through a GitCommitter records a real commit SHA in the ledger and git history."""
    import subprocess

    from terra.core.git_committer import GitCommitter

    async def scenario():
        env = await Env(tmp_path).setup()
        committer = GitCommitter(tmp_path)
        writer = WritePath(env.store, env.vector, data_root=tmp_path, committer=committer)
        note = _note("# Audited\n\nThis write is recorded in git.")
        loc = _loc(note)
        entry = await writer.write_note(note, loc, owner=OWNER)

        assert entry.git_rev is not None
        assert len(entry.git_rev) == 40 and all(c in "0123456789abcdef" for c in entry.git_rev)
        # The markdown file is in git history under its provenance path.
        log = subprocess.run(
            ["git", "-C", str(tmp_path), "log", "--oneline", "--", loc.relpath],
            capture_output=True,
            text=True,
        )
        assert log.returncode == 0 and log.stdout.strip(), "note not found in git history"
        await env.close()

    anyio.run(scenario)


def test_git_committer_degrades_gracefully_without_git(tmp_path):
    """If git is unavailable the committer returns None and never raises (write stays durable)."""
    from terra.core.git_committer import GitCommitter

    async def scenario():
        committer = GitCommitter(tmp_path)
        committer._git_available = False  # simulate a box without the git binary
        rev = await committer.commit("cases/c/projects/p/chats/ch/x.md", "msg")
        assert rev is None

    anyio.run(scenario)


# --------------------------------------------------------------------------- #
# The flagship: real multi-process SIGKILL crash proof (CI-sized)
# --------------------------------------------------------------------------- #


def test_concurrency_crash_proof(tmp_path):
    """A small run of the SIGKILL harness: N agents hammer shared notes, get killed mid-write,
    reconcile, and we prove zero corruption + bounded drift + a markdown-rebuildable index.

    The standalone harness (``python -m tests.harness.concurrency_harness``) runs larger
    configurations; this keeps CI fast while still firing real ``SIGKILL`` at concurrent
    writers.
    """
    from tests.harness.concurrency_harness import run_harness

    report = run_harness(tmp_path / "proof", workers=4, seconds=0.8, note_pool=8)
    assert not report.corrupt_files, f"markdown corruption: {report.corrupt_files}"
    assert report.unindexed_after_reconcile == 0, "drift remained after reconcile + drain"
    assert report.rebuilt_matches, "vector index not reproducible from markdown"
    assert report.passed
