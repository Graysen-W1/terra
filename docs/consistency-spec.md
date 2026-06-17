# Consistency Protocol Specification

> **This is the make-or-break problem.** Three stores — markdown (truth), relational
> (operational), vector (derived) — must never drift in a way that corrupts memory or
> produces an unexplainable retrieval. This document is the authoritative protocol. WS1
> implements it in `terra/core`; every other workstream must respect it (no workstream
> writes any store directly — all writes go through Terra's service).
>
> **Prime invariant:** markdown is the source of truth. The relational store and the vector
> index are *always* rebuildable from the markdown tree. A crash may leave a note un-indexed;
> it must **never** leave a vector hit pointing at a note that was never durable, nor a
> silently corrupted markdown file.

## 0. Vocabulary

- **Note** — one markdown file (`<id>.md`). See [`note-schema.md`](note-schema.md).
- **`content_hash`** — `sha256` of the canonical note **body** (UTF-8, LF, single trailing
  newline). The key the ledger uses to decide whether the index is current.
- **Ledger** — one relational row per note recording its operational state (below).
- **Lease / lock** — the advisory single-writer-per-note grant, held in the relational tier.

## 1. The consistency ledger (relational, one row per note)

| Column | Purpose |
|--------|---------|
| `note_id` (PK) | UUIDv7 note id. |
| `case`, `project`, `chat` | Scope / tenancy. |
| `rel_path` | Path to the markdown file under the data root. |
| `content_hash` | `sha256` of the body as **last committed to markdown**. |
| `git_rev` | Git commit of the last committed write (audit pointer). |
| `index_status` | `PENDING \| INDEXING \| INDEXED \| STALE \| FAILED \| TOMBSTONE`. |
| `indexed_hash` | `content_hash` the vector index was last built for. |
| `version` | Monotonic counter for **optimistic concurrency** (bumped per write). |
| `lock_owner` | Current lease holder (writer/session id), or null. |
| `lock_acquired_at`, `lock_expires_at` | Lease window; expired ⇒ crashed writer, reclaimable. |
| `created_at`, `updated_at`, `deleted_at` | Audit timestamps; `deleted_at` set on tombstone. |

**Currency invariant:** a note's index is current **iff**
`index_status == INDEXED AND indexed_hash == content_hash`. Any other combination means the
vector tier is behind the markdown truth and a re-index is owed.

The model is `terra.core.models.LedgerEntry` / `IndexStatus`. (Enum member values are
lower-case in code: `pending, indexing, indexed, stale, failed, tombstone` — store the
**value**, not the upper-case spelling used in prose above.)

**Backend mapping note (for WS5).** `LedgerEntry` nests a `NoteLocation`, but a relational
table is flat. Map the nested object to columns directly: `location.case → case`,
`location.project → project`, `location.chat → chat`, `location.filename → filename`,
`location.is_memory → is_memory` (or recompute `rel_path` from the location). **`is_memory`
must be persisted** (or `rel_path` stored) — without it, a distilled `memory/`-folder note is
resolved to the wrong path on reconcile and falsely tombstoned. A memory note lives at
`.../chats/<chat>/memory/<id>.md`; an ordinary note at `.../chats/<chat>/<id>.md`. The `content_hash` canonicalization is centralized in
`terra.core.models.compute_content_hash` (LF, single trailing newline) — backends must hash
through it, never re-implement it, so the write-time and reconcile-time hashes always agree.
The keyword/FTS index is a **derived** index like the vector index: a backend may maintain it
by reading the body from `location` and refreshing whenever `content_hash` changes; the
reconciler's re-stale and tombstone transitions are the signals that keep it from drifting.

## 2. Locking — behind `MetadataStore` so the protocol code is backend-identical

Single-writer-per-note. Acquired via `MetadataStore.acquire_lock(note_id, owner, ttl)`,
which returns a `NoteLock` whose `token` is required to release/refresh.

- **Postgres:** `pg_try_advisory_xact_lock(hashtext(note_id))` for the write transaction,
  **plus** the row-level `lock_owner` + lease (`lock_expires_at`) for the edit window that
  spans more than one transaction.
- **SQLite (desktop):** lease row claimed via `BEGIN IMMEDIATE` with **WAL** mode enabled.

An **expired lease** means the holder crashed; reconciliation reclaims it
(`reclaim_expired_locks`). The lease TTL bounds how long a crashed writer blocks a note.
Concurrency is resolved **here** — never via git merge.

## 3. The write path (markdown authoritative)

For a create or update of note `N`:

1. **Acquire** the lock/lease for `N`. If held by another live owner ⇒ reject
   (`LockHeldError`); the caller backs off. Agents never bypass this.
2. **Compute** `content_hash` from the canonical body.
3. **Atomically write the markdown** (crash-safe, same directory):
   1. write a temp file `…/<id>.md.tmp` in the **same directory** as the target;
   2. `fsync(temp)`;
   3. `os.rename(temp, final)` — atomic on POSIX within a filesystem;
   4. `fsync(dir)` — so the rename itself is durable.
4. **One relational transaction** (the durability boundary): upsert note metadata + ledger
   row with the new `content_hash`, `index_status = PENDING`, and **bumped `version`**
   (optimistic-concurrency check: reject with `ConcurrencyError` if the row changed under us).
   **Commit. This commit is the durability boundary of the write.**
5. **Enqueue the re-index OUTSIDE the transaction** (after commit).
6. **Re-indexer** (asynchronous): `INDEXING` → chunk + embed the body → `upsert_note_chunks`
   (replace all chunks for `N`) → set `INDEXED` with `indexed_hash = content_hash`.

**Git commit** happens on or after step 4 — git is the **audit trail**, recording the
committed write; it is never used to resolve concurrency.

### Why this ordering is safe

Markdown + ledger are committed **before** the vector write. So a crash at any point leaves
at worst a note in `PENDING`/`STALE` — fully rebuildable from markdown — and **never** a
vector hit pointing at a note that was never durable. The vector index can lag the truth; it
can never lead it.

## 4. Reconciliation (startup + periodic; markdown always wins)

Walk the ledger and the markdown tree and repair every divergence:

| Observed state | Repair |
|----------------|--------|
| On-disk body hash ≠ ledger `content_hash` | Markdown wins: set `content_hash` to disk, mark `STALE`, enqueue re-index. |
| Ledger row exists, file missing | Tombstone the row and **delete its vectors**. |
| File exists, no ledger row | **Adopt** it: create a ledger row, mark `PENDING`, enqueue re-index. |
| `INDEXED` but `indexed_hash ≠ content_hash` | Mark `STALE`, enqueue re-index. |
| Vectors exist for a tombstoned/missing note | Delete those vectors. |
| Expired lease (`lock_expires_at` in the past) | Clear the lock, sweep leftover `*.tmp`, reconcile that note. |

**Full rebuild:** because the vector index is 100% derivable from the markdown tree,
reconciliation can `clear()` the index and re-index every note from disk. This is the
disaster-recovery guarantee that makes "markdown is the only source of truth" real.

## 5. Crash-safety test harness (flagship deliverable)

`tests/harness/concurrency_harness.py` (WS1/WS8). It must:

- spin up **N concurrent agents** writing and reading notes through the Terra service;
- **`SIGKILL` the process mid-write** (at adversarial points — see below);
- run reconciliation on restart;
- **assert**: zero corruption (every markdown file parses and `hash_matches()`); bounded
  drift (**at most one note left `PENDING`** per killed write); and a freshly rebuilt vector
  index **matches the markdown tree** exactly.

### Edge cases the harness must exercise

1. **Crash between `rename` and ledger commit** — recovery re-hashes the file on disk and
   adopts/repairs it (the file is durable; the ledger simply catches up).
2. **Crash mid-vector-write** — re-index is **idempotent** (`upsert_note_chunks` replaces
   all chunks by `note_id`), so retry converges with no duplicates.
3. **Leftover `*.tmp` files** — swept on startup reconciliation.
4. **Lost-update prevention** — two writers racing the same note are serialized by the
   lock + `version` check, **not** by a git merge; the loser gets `ConcurrencyError`.

**Idempotency everywhere:** every mutating operation is keyed by `note_id` and safe to
replay after a crash.

## 6. Rules every workstream must honor

- All store mutations go through WS1's write API. **No workstream writes markdown, the
  relational store, or the vector index directly.**
- The vector index is treated as disposable: never read it as truth, never repair markdown
  *from* it.
- Reconciliation is the only component allowed to delete vectors or adopt orphan files.
- Errors are explicit (`LockHeldError`, `ConcurrencyError`, `StoreError`, …). No silent
  failure — a write either reaches the durability boundary or raises.
