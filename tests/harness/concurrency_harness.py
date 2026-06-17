"""Concurrency + crash harness — the flagship proof of the three-store consistency protocol.

This is the make-or-break test (consistency-spec §5). It:

1. spins up **N concurrent OS-process "agents"** that hammer a *shared* pool of notes through
   the real :class:`~terra.core.write_path.WritePath` (contending on the single-writer lock);
2. **``SIGKILL``s them mid-write** — no cleanup, no chance to finish a rename, a ledger
   commit, or a vector write;
3. runs **reconciliation** on the survivors' wreckage (markdown is authoritative);
4. **proves**: zero corruption (every markdown file parses and its body matches its hash);
   bounded drift (after reconcile + drain, no note is left un-indexed); and the vector index,
   rebuilt from scratch, **matches the markdown tree exactly**.

The relational ledger is SQLite in WAL mode, so a ``SIGKILL`` mid-commit is recovered to a
consistent state by SQLite itself on the next open — which is the whole point of delegating
concurrency to the operational tier rather than to git.

Run standalone (writes a fresh report)::

    python -m tests.harness.concurrency_harness --workers 8 --seconds 2.0

Or via pytest (a smaller, CI-sized run) — see ``test_concurrency_crash_proof`` below.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import pathlib
import random
import signal
import sys
import time
from dataclasses import dataclass, field

import anyio

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from terra.core import ledger  # noqa: E402
from terra.core.interfaces import ConcurrencyError, LockHeldError  # noqa: E402
from terra.core.layout import path_for_note_location  # noqa: E402
from terra.core.models import (  # noqa: E402
    IndexStatus,
    Note,
    NoteLocation,
    NoteType,
    compute_content_hash,
)
from terra.core.notes import parse_note  # noqa: E402
from terra.core.reconcile import Reconciler  # noqa: E402
from terra.core.write_path import ReindexWorker, WritePath  # noqa: E402
from tests.harness import DeterministicIndexer, FileVectorIndex, ReferenceSqliteStore  # noqa: E402

CASE, PROJECT, CHAT = "case1", "proj1", "chat1"
WORKER_LOCK_TTL = 2.0  # short lease so a crashed worker's note is promptly reclaimable


@dataclass
class ProofReport:
    workers: int
    note_pool: int
    files_on_disk: int = 0
    corrupt_files: list[str] = field(default_factory=list)
    reclaimed_locks: int = 0
    swept_tmp: int = 0
    adopted: int = 0
    restaled: int = 0
    tombstoned: int = 0
    unindexed_after_reconcile: int = 0
    rebuilt_matches: bool = False
    indexed_notes: int = 0
    passed: bool = False

    def summary(self) -> str:
        lines = [
            f"workers={self.workers} note_pool={self.note_pool}",
            f"files_on_disk={self.files_on_disk} corrupt={len(self.corrupt_files)}",
            f"reclaimed_locks={self.reclaimed_locks} swept_tmp={self.swept_tmp}",
            f"adopted={self.adopted} restaled={self.restaled} tombstoned={self.tombstoned}",
            f"unindexed_after_reconcile={self.unindexed_after_reconcile}",
            f"indexed_notes={self.indexed_notes} rebuilt_matches={self.rebuilt_matches}",
            f"PROOF {'PASSED' if self.passed else 'FAILED'}",
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Worker process: hammer the shared note pool until SIGKILL'd
# --------------------------------------------------------------------------- #


def _worker(db_path: str, data_root: str, note_ids: list[str], worker_id: int, seed: int) -> None:
    """Loop forever writing/indexing shared notes. Designed to be ``SIGKILL``'d mid-write."""
    rng = random.Random(seed)
    owner = f"agent-{worker_id}"

    async def loop() -> None:
        store = ReferenceSqliteStore(db_path)
        await store.initialize()
        vector = FileVectorIndex(pathlib.Path(data_root) / "vectors", dim=16)
        await vector.initialize()
        indexer = DeterministicIndexer(dim=16)
        writer = WritePath(store, vector, data_root=data_root, lock_ttl_seconds=WORKER_LOCK_TTL)
        worker = ReindexWorker(
            store, vector, indexer, data_root=data_root,
            embedder_model=indexer.model, embedder_dim=indexer.embedding_dim,
        )
        i = 0
        while True:
            i += 1
            note_id = rng.choice(note_ids)
            body = (
                f"# Note {note_id}\n\n"
                f"Written by {owner} iteration {i} nonce {rng.random()}.\n\n"
                f"Second paragraph for chunking, {owner}/{i}."
            )
            note = Note.create(id=note_id, body=body, type=NoteType.memory, tags=["harness"])
            loc = NoteLocation(case=CASE, project=PROJECT, chat=CHAT, note_id=note_id)
            try:
                await writer.write_note(note, loc, owner=owner)
            except (LockHeldError, ConcurrencyError):
                continue  # another agent holds it; back off and try a different note
            # Occasionally index so a kill can also land mid-vector-write.
            if rng.random() < 0.5:
                await worker.run_once(limit=4)

    anyio.run(loop)


# --------------------------------------------------------------------------- #
# Parent: spawn, kill, reconcile, prove
# --------------------------------------------------------------------------- #


async def _reconcile_and_prove(db_path: str, data_root: str, report: ProofReport) -> ProofReport:
    indexer = DeterministicIndexer(dim=16)
    store = ReferenceSqliteStore(db_path)
    await store.initialize()
    vector = FileVectorIndex(pathlib.Path(data_root) / "vectors", dim=indexer.embedding_dim)
    await vector.initialize()
    worker = ReindexWorker(
        store, vector, indexer, data_root=data_root,
        embedder_model=indexer.model, embedder_dim=indexer.embedding_dim,
    )
    reconciler = Reconciler(
        store, vector, data_root=data_root, indexer=indexer,
        embedder_model=indexer.model, embedder_dim=indexer.embedding_dim,
    )

    # (1) zero corruption: every markdown file is whole and matches its recorded hash.
    cases = pathlib.Path(data_root) / "cases"
    files = sorted(cases.rglob("*.md")) if cases.exists() else []
    report.files_on_disk = len(files)
    for path in files:
        try:
            note = parse_note(path.read_text(encoding="utf-8"))
            if not note.hash_matches():
                report.corrupt_files.append(str(path))
        except Exception as exc:  # a torn/garbage file would land here
            report.corrupt_files.append(f"{path}: {exc!r}")

    # (2) reconcile the wreckage, then drain the re-index queue.
    rec = await reconciler.reconcile()
    report.reclaimed_locks = rec.reclaimed_locks
    report.swept_tmp = rec.swept_tmp
    report.adopted = rec.adopted
    report.restaled = rec.restaled
    report.tombstoned = rec.tombstoned
    await worker.drain()

    # (3) bounded drift: after reconcile + drain, NO live note is left un-indexed.
    entries = await store.list_ledger_entries()
    live = [e for e in entries if e.index_status is not IndexStatus.tombstone]
    report.unindexed_after_reconcile = sum(1 for e in live if not ledger.is_index_current(e))
    report.indexed_notes = len(live)

    # Every live, indexed entry must agree with the markdown truth on disk.
    hash_consistent = True
    for e in live:
        path = path_for_note_location(data_root, e.location)
        if path.exists():
            disk_hash = compute_content_hash(parse_note(path.read_text(encoding="utf-8")).body)
            if e.content_hash != disk_hash or (
                ledger.is_index_current(e) and e.indexed_hash != disk_hash
            ):
                hash_consistent = False

    # (4) the index is 100% rebuildable from markdown: rebuild and compare.
    before = vector.snapshot()
    await reconciler.rebuild_index()
    after = vector.snapshot()
    report.rebuilt_matches = before == after

    report.passed = (
        not report.corrupt_files
        and report.unindexed_after_reconcile == 0
        and report.rebuilt_matches
        and hash_consistent
    )
    await store.close()
    return report


def run_harness(
    workdir: pathlib.Path,
    *,
    workers: int = 8,
    seconds: float = 2.0,
    note_pool: int = 12,
) -> ProofReport:
    """Run the full crash proof in ``workdir`` and return the :class:`ProofReport`."""
    workdir.mkdir(parents=True, exist_ok=True)
    db_path = str(workdir / "ops.db")
    data_root = str(workdir)

    # Initialize the database/schema once before forking writers.
    async def _init() -> None:
        store = ReferenceSqliteStore(db_path)
        await store.initialize()
        await store.close()
        await FileVectorIndex(workdir / "vectors", dim=16).initialize()

    anyio.run(_init)

    note_ids = [f"note-{i:04d}" for i in range(note_pool)]
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_worker, args=(db_path, data_root, note_ids, w, 1000 + w))
        for w in range(workers)
    ]
    for p in procs:
        p.start()

    # Let them contend, then SIGKILL them mid-write — the adversarial moment.
    time.sleep(seconds)
    for p in procs:
        if p.pid is not None:
            try:
                os.kill(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for p in procs:
        p.join(timeout=10)

    # Wait out the lease TTL so crashed writers' leases are expired and reclaimable.
    time.sleep(WORKER_LOCK_TTL + 0.5)

    report = ProofReport(workers=workers, note_pool=note_pool)
    return anyio.run(_reconcile_and_prove, db_path, data_root, report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Terra three-store consistency crash proof")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--note-pool", type=int, default=12)
    parser.add_argument("--workdir", default="")
    args = parser.parse_args(argv)

    import tempfile

    workdir = (
        pathlib.Path(args.workdir)
        if args.workdir
        else pathlib.Path(tempfile.mkdtemp(prefix="terra-proof-"))
    )
    report = run_harness(
        workdir, workers=args.workers, seconds=args.seconds, note_pool=args.note_pool
    )
    print(report.summary())
    if report.corrupt_files:
        print("CORRUPT FILES:", *report.corrupt_files, sep="\n  ")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
