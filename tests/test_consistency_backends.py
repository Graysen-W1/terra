"""Three-store consistency crash proof against the REAL WS5 backends.

WS1's `tests/harness` proves the consistency protocol against *reference* test
doubles. This module reuses WS1's proven building blocks — :class:`WritePath`,
:class:`ReindexWorker`, :class:`Reconciler`, and the harness
:class:`DeterministicIndexer` — but wires in the **concrete WS5 stores** so the
proof runs end-to-end on the storage that actually ships:

* **embedded desktop stack** — :class:`SqliteStore` + :class:`SqliteVecIndex`
  (always run);
* **server operational store** — :class:`PostgresStore` (gated on
  ``TERRA_TEST_POSTGRES_DSN``; paired with the embedded vector index since a
  shared Qdrant server is not assumed in CI — the proof here targets the
  operational tier where concurrency/consistency lives).

The shape mirrors ``tests/harness/concurrency_harness.py`` (which we import from
but do not modify): spawn N OS-process agents hammering a shared note pool
through the real write path, ``SIGKILL`` them mid-write, reconcile the wreckage,
and prove **zero corruption**, **bounded drift** (nothing left un-indexed), and a
**rebuilt-from-markdown index that matches the pre-crash index exactly**.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pathlib
import random
import signal
import time
from typing import Any

import anyio
import pytest

from terra.core import ledger
from terra.core.interfaces import ConcurrencyError, LockHeldError
from terra.core.models import (
    IndexStatus,
    Note,
    NoteLocation,
    NoteType,
    compute_content_hash,
)
from terra.core.notes import parse_note
from terra.core.reconcile import Reconciler
from terra.core.write_path import ReindexWorker, WritePath, resolve_note_path
from tests.harness import DeterministicIndexer

pytest.importorskip("apsw")
pytest.importorskip("sqlite_vec")

from terra.stores.embedded_vector import SqliteVecIndex  # noqa: E402
from terra.stores.sqlite_store import SqliteStore  # noqa: E402

CASE, PROJECT, CHAT = "case1", "proj1", "chat1"
DIM = 16  # must match DeterministicIndexer's embedding dim
LOCK_TTL = 2.0  # short lease so a crashed worker's note is promptly reclaimable

_PG_DSN = os.environ.get("TERRA_TEST_POSTGRES_DSN")


def _make_stores(
    backend: str, *, store_path: str, vec_path: str, dsn: str | None, data_root: str
) -> tuple[Any, SqliteVecIndex]:
    """Build the (MetadataStore, VectorIndex) pair for a backend.

    Imported lazily so the SQLite-only run never needs asyncpg.
    """
    if backend == "sqlite":
        store: Any = SqliteStore(store_path, data_root=data_root)
    elif backend == "postgres":
        from terra.stores.postgres_store import PostgresStore

        store = PostgresStore(dsn, data_root=data_root)
    else:  # pragma: no cover - defensive
        raise ValueError(f"unknown backend {backend!r}")
    vector = SqliteVecIndex(vec_path, embedding_dim=DIM)
    return store, vector


# --------------------------------------------------------------------------- #
# Worker process: hammer the shared note pool until SIGKILL'd.
# Module-level so the "spawn" start method can pickle it by reference.
# --------------------------------------------------------------------------- #


def _worker(
    backend: str,
    store_path: str,
    vec_path: str,
    dsn: str | None,
    data_root: str,
    note_ids: list[str],
    worker_id: int,
    seed: int,
) -> None:
    rng = random.Random(seed)
    owner = f"agent-{worker_id}"

    async def loop() -> None:
        store, vector = _make_stores(
            backend, store_path=store_path, vec_path=vec_path, dsn=dsn,
            data_root=data_root,
        )
        await store.initialize()
        await vector.initialize()
        indexer = DeterministicIndexer(dim=DIM)
        writer = WritePath(store, vector, data_root=data_root, lock_ttl_seconds=LOCK_TTL)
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
            # Ids prefixed "mem-" are written as memory-subfolder notes
            # (is_memory=True -> .../chats/<chat>/memory/<id>.md). This is the
            # scenario that false-tombstones if the ledger drops is_memory.
            is_mem = note_id.startswith("mem-")
            note = Note.create(id=note_id, body=body, type=NoteType.memory, tags=["x"])
            loc = NoteLocation(
                case=CASE, project=PROJECT, chat=CHAT, note_id=note_id,
                is_memory=is_mem,
            )
            try:
                await writer.write_note(note, loc, owner=owner)
            except (LockHeldError, ConcurrencyError):
                continue  # contended; back off and try another note
            if rng.random() < 0.5:  # sometimes index, so a kill can land mid-vector-write
                await worker.run_once(limit=4)

    anyio.run(loop)


# --------------------------------------------------------------------------- #
# Parent: reconcile the wreckage and prove the invariants.
# --------------------------------------------------------------------------- #


async def _reconcile_and_prove(
    backend: str, store_path: str, vec_path: str, dsn: str | None, data_root: str
) -> dict[str, Any]:
    store, vector = _make_stores(
        backend, store_path=store_path, vec_path=vec_path, dsn=dsn, data_root=data_root
    )
    await store.initialize()
    await vector.initialize()
    indexer = DeterministicIndexer(dim=DIM)
    worker = ReindexWorker(
        store, vector, indexer, data_root=data_root,
        embedder_model=indexer.model, embedder_dim=indexer.embedding_dim,
    )
    reconciler = Reconciler(
        store, vector, data_root=data_root, indexer=indexer,
        embedder_model=indexer.model, embedder_dim=indexer.embedding_dim,
    )

    # (1) zero corruption: every markdown file parses and matches its recorded hash.
    cases = pathlib.Path(data_root) / "cases"
    files = sorted(cases.rglob("*.md")) if cases.exists() else []
    corrupt: list[str] = []
    for path in files:
        try:
            note = parse_note(path.read_text(encoding="utf-8"))
            if not note.hash_matches():
                corrupt.append(str(path))
        except Exception as exc:  # noqa: BLE001 - a torn/garbage file lands here
            corrupt.append(f"{path}: {exc!r}")

    # (2) reconcile the wreckage, then drain the re-index queue.
    await reconciler.reconcile()
    await worker.drain()

    # (3) bounded drift: after reconcile + drain, NO live note is left un-indexed,
    #     and every live entry agrees with the markdown truth on disk. Path
    #     resolution goes through resolve_note_path so memory notes (is_memory=True)
    #     resolve to .../memory/<id>.md, not the chat root.
    entries = await store.list_ledger_entries()
    live = [e for e in entries if e.index_status is not IndexStatus.tombstone]
    unindexed = sum(1 for e in live if not ledger.is_index_current(e))
    hash_ok = True
    for e in live:
        path = resolve_note_path(data_root, e.location)
        if path.exists():
            disk_hash = compute_content_hash(
                parse_note(path.read_text(encoding="utf-8")).body
            )
            if e.content_hash != disk_hash or (
                ledger.is_index_current(e) and e.indexed_hash != disk_hash
            ):
                hash_ok = False

    # (3b) memory-note false-tombstone guard: every memory note ON DISK must be a
    #      LIVE ledger entry (is_memory preserved -> reconcile resolved its path and
    #      did NOT tombstone it). A dropped is_memory would tombstone these silently.
    memory_files = {p.stem for p in files if p.parent.name == "memory"}
    live_memory = {e.location.note_id for e in live if e.location.is_memory}
    memory_consistent = memory_files == live_memory

    # (4) the index is 100% rebuildable from markdown: rebuild and compare.
    before = await vector.snapshot()
    await reconciler.rebuild_index()
    after = await vector.snapshot()

    await store.close()
    await vector.close()
    return {
        "files": len(files),
        "corrupt": corrupt,
        "unindexed": unindexed,
        "hash_ok": hash_ok,
        "rebuilt_matches": before == after,
        "live": len(live),
        "memory_on_disk": len(memory_files),
        "memory_consistent": memory_consistent,
    }


def _run_crash_proof(
    backend: str,
    workdir: pathlib.Path,
    *,
    workers: int,
    seconds: float,
    note_pool: int,
    dsn: str | None = None,
) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    store_path = str(workdir / "ops.db")
    vec_path = str(workdir / "vec.db")
    data_root = str(workdir)

    async def _init() -> None:
        store, vector = _make_stores(
            backend, store_path=store_path, vec_path=vec_path, dsn=dsn,
            data_root=data_root,
        )
        await store.initialize()
        await vector.initialize()
        await store.close()
        await vector.close()

    anyio.run(_init)

    # Half chat-root notes, half memory-subfolder notes (is_memory=True), so the
    # crash proof exercises the memory-note path the ledger must persist.
    note_ids = [f"note-{i:04d}" for i in range(note_pool)] + [
        f"mem-{i:04d}" for i in range(note_pool)
    ]
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_worker,
            args=(backend, store_path, vec_path, dsn, data_root, note_ids, w, 1000 + w),
        )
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
        p.join(timeout=15)

    # Wait out the lease TTL so crashed writers' leases are expired/reclaimable.
    time.sleep(LOCK_TTL + 0.5)
    return anyio.run(
        _reconcile_and_prove, backend, store_path, vec_path, dsn, data_root
    )


def _assert_proof(report: dict[str, Any]) -> None:
    assert report["files"] > 0, "workers wrote no notes — harness did not exercise the path"
    assert report["corrupt"] == [], f"corrupt markdown after crash: {report['corrupt']}"
    assert report["unindexed"] == 0, (
        f"{report['unindexed']} live notes left un-indexed after reconcile+drain (drift)"
    )
    assert report["hash_ok"], "a ledger entry disagrees with the markdown on disk"
    assert report["rebuilt_matches"], "index rebuilt from markdown != pre-crash index"
    assert report["memory_on_disk"] > 0, "no memory-subfolder notes were written"
    assert report["memory_consistent"], (
        "a memory note on disk was false-tombstoned (is_memory not persisted/resolved)"
    )


def test_sqlite_full_stack_crash_proof(tmp_path: pathlib.Path) -> None:
    """Embedded desktop stack (SqliteStore + SqliteVecIndex) survives SIGKILL."""
    report = _run_crash_proof(
        "sqlite", tmp_path / "run", workers=4, seconds=1.0, note_pool=8
    )
    _assert_proof(report)


@pytest.mark.skipif(
    _PG_DSN is None, reason="set TERRA_TEST_POSTGRES_DSN to run the Postgres crash proof"
)
def test_postgres_store_crash_proof(tmp_path: pathlib.Path) -> None:
    """Server operational store (PostgresStore) survives concurrent-write + SIGKILL."""
    pytest.importorskip("asyncpg")
    import asyncpg

    async def _clean() -> None:
        conn = await asyncpg.connect(_PG_DSN)
        try:
            await conn.execute(
                "DROP TABLE IF EXISTS ledger, reindex_queue, note_meta CASCADE"
            )
        finally:
            await conn.close()

    anyio.run(_clean)
    report = _run_crash_proof(
        "postgres", tmp_path / "run", workers=4, seconds=1.0, note_pool=8, dsn=_PG_DSN
    )
    _assert_proof(report)
