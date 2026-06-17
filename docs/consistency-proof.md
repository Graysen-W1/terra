# Consistency Proof Report

> The make-or-break claim of Terra is that markdown, the relational ledger, and the vector
> index **never drift into corruption**, even under concurrent writers and a hard crash. This
> report records how that claim is tested and the evidence that it holds. It accompanies the
> protocol in [`consistency-spec.md`](consistency-spec.md); read that first.

## 1. What is being proven

For the write path and reconciliation (`terra/core/{write_path,locking,ledger,reconcile}.py`):

1. **Zero corruption.** No crash, at any point, leaves a torn or half-written markdown file.
   Every file on disk parses and its body matches its recorded `content_hash`.
2. **Bounded drift.** After a crash and one reconciliation pass (+ draining the re-index
   queue), **no live note is left un-indexed** — every non-deleted note ends `INDEXED` with
   `indexed_hash == content_hash`. The vector index may lag the markdown truth transiently; it
   never leads it, and reconciliation always closes the gap.
3. **Markdown is rebuildable truth.** The vector index, dropped and rebuilt purely from the
   markdown tree, is **identical** to the incrementally-maintained index. If the relational
   store or the vector index were lost entirely, both are recovered from markdown alone.
4. **Single-writer correctness.** Concurrent writers to the same note are serialized by the
   advisory lease; a lost update is rejected by the lock + `version` check — never resolved by
   a git merge.

## 2. How it is tested

Two complementary harnesses, both runnable without any external service (they use a reference
SQLite-WAL `MetadataStore` and a file-backed `VectorIndex` in `tests/harness/`, which model the
*desktop* concurrency story; the same protocol runs unchanged over Postgres/Qdrant via WS5).

### 2a. Deterministic edge-case tests — `tests/test_consistency.py`

Each crash edge case from consistency-spec §5 is reproduced at a *precise* step and the repair
asserted:

| Test | Proves |
|------|--------|
| `test_write_then_index_makes_note_current` | Happy path: write → `PENDING` → indexed → current. |
| `test_update_bumps_version_and_restales` | An edit bumps `version`, re-opens indexing, converges. |
| `test_second_writer_is_locked_out` | Single-writer lock excludes a second owner. |
| `test_expired_lease_is_reclaimable` | A crashed writer's expired lease is reclaimed. |
| `test_optimistic_concurrency_rejects_lost_update` | Stale `version` ⇒ `ConcurrencyError` (no lost update). |
| `test_crash_between_rename_and_ledger_commit_is_adopted` | File on disk, no ledger row ⇒ reconciliation **adopts** and indexes it. |
| `test_reindex_is_idempotent_after_midwrite_crash` | Re-running an interrupted index replaces, never duplicates, chunks. |
| `test_reconcile_sweeps_leftover_tmp` | Leftover `*.tmp` from a torn write is swept on startup. |
| `test_handedit_body_is_detected_and_reindexed` | A behind-Terra's-back body edit is detected; markdown wins; re-index. |
| `test_delete_tombstones_and_purges_vectors` | Delete tombstones the row and purges vectors (idempotently). |
| `test_ledger_row_without_file_is_tombstoned` | Ledger row whose file vanished is tombstoned. |
| `test_full_rebuild_matches_incremental_index` | Index rebuilt from markdown == incremental index. |

### 2b. Stochastic crash proof — `tests/harness/concurrency_harness.py`

`N` concurrent OS-process "agents" hammer a **shared pool** of notes through the real
`WritePath` (contending on the single-writer lock and interleaving re-index runs). The parent
`SIGKILL`s them all mid-write — no cleanup — then waits out the lease TTL, runs reconciliation,
drains the re-index queue, and asserts the four properties above. The relational ledger is
SQLite in WAL mode, so a `SIGKILL` mid-commit is recovered to a consistent state by SQLite on
the next open. Run it directly:

```bash
python -m tests.harness.concurrency_harness --workers 8 --seconds 2.0 --note-pool 12
```

A CI-sized version runs as `test_concurrency_crash_proof` in the test suite.

## 3. Results

All 12 deterministic tests pass, and the stochastic crash proof passes repeatedly under
heavier contention. Representative runs (8–12 concurrent agents, `SIGKILL`'d mid-write):

```
workers=8  note_pool=12   files_on_disk=12  corrupt=0
  reclaimed_locks=1  swept_tmp=0  adopted=0  restaled=12  tombstoned=0
  unindexed_after_reconcile=0   indexed_notes=12   rebuilt_matches=True   PROOF PASSED

workers=12 note_pool=20   files_on_disk=20  corrupt=0
  unindexed_after_reconcile=0   indexed_notes=20   rebuilt_matches=True   PROOF PASSED   (×3 runs)
```

Across runs: **`corrupt=0`** (zero corruption), **`unindexed_after_reconcile=0`** (bounded
drift fully repaired by one reconciliation pass), and **`rebuilt_matches=True`** (the index is
byte-for-byte reproducible from markdown). Crashed writers' leases are reclaimed; any leftover
temp files are swept. The narrow "killed between rename and ledger commit" window is rarely hit
by random `SIGKILL` (`adopted` is usually 0 in a short run) but is covered deterministically by
`test_crash_between_rename_and_ledger_commit_is_adopted`.

## 4. Scope and honest limits

- The harness uses **reference** stores (SQLite + file index), not the production Postgres +
  Qdrant / sqlite-vec backends (WS5). The protocol code under test (`terra/core`) is identical
  in production; WS5 must run the same proof against its concrete stores to extend the
  guarantee end-to-end. SQLite-WAL is, however, exactly the desktop concurrency model.
- This proves **correctness under crash and contention**, not throughput. Consistent with
  Terra's honest scope, we make no infinite-scale concurrent-write claim — concurrency is
  delegated to the operational tier, and the value proven here is *auditable, sovereign,
  non-corrupting* memory.
- `SIGKILL` models process death; it does not model a lying filesystem (e.g. an `fsync` that
  silently fails). Terra relies on POSIX `rename`/`fsync` durability, as documented in the spec.

## 5. Reproducing

```bash
pip install -e ".[dev]"
pytest tests/test_consistency.py -q                       # deterministic edge cases + CI proof
python -m tests.harness.concurrency_harness --workers 12 --seconds 2 --note-pool 20   # heavier
```
