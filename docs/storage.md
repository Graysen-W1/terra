# Terra Storage Backends (WS5)

This document specifies the **storage tier**: the concrete backends that implement Terra's two
storage interfaces so the *same* core engine ships as both a double-click macOS app and a
multi-user Docker server. It is the contract for the WS5 modules under `terra/stores/`:

| Module | Class | Implements | Distribution |
| --- | --- | --- | --- |
| `terra/stores/onnx_embedder.py` | `OnnxEmbedder` | the [`Embedder`](../terra/index/embedder.py) protocol | **both** |
| `terra/stores/sqlite_store.py` | `SqliteStore` | [`MetadataStore`](../terra/core/interfaces.py) | desktop |
| `terra/stores/embedded_vector.py` | `SqliteVecIndex` | [`VectorIndex`](../terra/core/interfaces.py) | desktop |
| `terra/stores/postgres_store.py` | `PostgresStore` | [`MetadataStore`](../terra/core/interfaces.py) | server |
| `terra/stores/qdrant_index.py` | `QdrantIndex` | [`VectorIndex`](../terra/core/interfaces.py) | server |

> **The backends are the derived/operational tiers — never the source of truth.** Markdown on
> disk is authoritative; everything in SQLite/Postgres/Qdrant is rebuildable from it. The engine
> talks to storage **only** through `MetadataStore` and `VectorIndex` ([interfaces.py](../terra/core/interfaces.py)),
> so no part of `terra.core` imports a concrete backend — they are injected. That seam is what
> lets one core ship two ways.

---

## 1. Two distributions, one core

The same markdown tree (`cases/<case>/projects/<project>/chats/<chat>/<note-id>.md`) is identical
in both forms. Only the operational + index tiers differ:

| Tier | Desktop (`.dmg`) | Server (Docker) |
| --- | --- | --- |
| Source of truth | Markdown on disk | Markdown on disk |
| Operational (`MetadataStore`) | **SQLite** (`SqliteStore`, via apsw) | **Postgres** (`PostgresStore`, via asyncpg) |
| Vector index (`VectorIndex`) | **sqlite-vec** (`SqliteVecIndex`) | **Qdrant** (`QdrantIndex`) |
| Embedder | `OnnxEmbedder` (bge-small-en-v1.5, ONNX) | `OnnxEmbedder` (same model) |
| Concurrency | one process, serialized connection | connection pool, row locks |

The desktop form is **single-user, zero-setup**: no server, no Docker, double-click to run. The
server form is **multi-user, on-prem**. Because both go through the same interfaces, a note
written on the desktop and re-indexed on the server lands in the same place — the embedder is
byte-for-byte the same ONNX model, so vectors are comparable across distributions.

### Installing the extras

Backends live in optional extras so the core import path stays dependency-light:

```bash
pip install 'terra[desktop]'   # apsw, sqlite-vec, onnxruntime, tokenizers
pip install 'terra[server]'    # asyncpg, qdrant-client
```

A backend imports its heavy dependency **lazily** (inside `initialize()` / first use), so simply
importing `terra.stores` never drags in a server or desktop dependency. `terra.stores.__init__`
exposes the store classes via `__getattr__` for the same reason.

---

## 2. The embedder (`OnnxEmbedder`)

Terra is model-agnostic, but ships one good default: **`BAAI/bge-small-en-v1.5`** (384-dim),
exported to ONNX and run through **onnxruntime** — deliberately **no torch**, to keep the `.dmg`
lean. The *same* ONNX model runs in both distributions for index parity.

It implements WS3's [`Embedder`](../terra/index/embedder.py) protocol — `dim`,
`embed_documents(texts)`, `embed_query(text)` — so WS3 retrieval consumes it without knowing it
is ONNX. The mechanics follow the model authors' guidance (FlagEmbedding):

1. **Tokenize** with the HuggingFace `tokenizers` library (padding + truncation to 512 tokens).
2. **Run** the ONNX session to get `last_hidden_state`.
3. **Pool** with **CLS pooling** — the `[CLS]` token's hidden state, which BGE is trained to use
   as the sentence embedding.
4. **L2-normalize**, so cosine similarity is a plain dot product (what both vector indexes use).

For retrieval, `embed_query` prepends the BGE instruction
`"Represent this sentence for searching relevant passages:"` to queries **only** (never to
passages) — the asymmetric setup BGE is trained for. `embed_documents` does not.

### Model weights

The ONNX weights and `tokenizer.json` are **not committed** (large, rebuildable — they are
`*.onnx`-ignored). The desktop bundle / server image places them on disk; point the embedder at
them with `OnnxEmbedder.from_pretrained(model_dir)` or the `TERRA_EMBEDDER_DIR` environment
variable. A dimension mismatch between the model and the configured `dim` fails loudly on the
first `embed()` — a wrong-width vector must never reach the index.

```python
from terra.stores import OnnxEmbedder

emb = OnnxEmbedder.from_pretrained("/opt/terra/models/bge-small-en-v1.5")
vectors = emb.embed_documents(["a note body", "another"])   # list[list[float]], unit-norm
qvec = emb.embed_query("how does locking work?")
```

---

## 3. The vector index (`VectorIndex`)

Both `SqliteVecIndex` (sqlite-vec) and `QdrantIndex` (Qdrant) implement the same contract:

* **`upsert_note_chunks(note_id, chunks)` replaces *all* chunks for a note** (delete-by-note,
  then insert). Replace-by-note — not append — is what makes the re-index path idempotent and
  crash-safe: a retry after a mid-write crash converges to the right state.
* **`delete_note` / `clear`** are idempotent.
* **`search(query_vector, *, note_ids=None, filters=None, limit=20)`** returns ranked
  `ScoredChunk`s with cosine score (higher = better, ready for RRF fusion).

### Scope filtering — the `note_ids` allowlist (Option A)

`EmbeddedChunk` carries no case/project/chat/tags/type/date, so the vector index has **no scope
data of its own** — and that is deliberate. Putting scope in the index would create a *second*
source of scope truth that can drift and leak across tenants. Instead:

> The caller (WS3 retrieval) resolves a `RetrievalFilter` into the set of allowed `note_ids` via
> the `MetadataStore`, then passes them to `search(..., note_ids=[...])`. The index restricts the
> KNN to that allowlist. **The relational pre-filter is authoritative.**

- `SqliteVecIndex` enforces it with `WHERE note_id IN (...)` alongside the `vec0` KNN
  (`note_id` is the partition key).
- `QdrantIndex` enforces it with a `MatchAny` filter on the `note_id` payload.

An explicitly empty allowlist (`note_ids=[]`) means "nothing is in scope" and returns no hits.
The `filters` argument is accepted for forward-compatibility but is **not** relied on for
tenancy — `note_ids` is the binding constraint.

### Provenance at search time

`search` returns the provenance the index can know on its own — `note_id`, `chunk_id`,
`heading_breadcrumb` — and leaves `file_path` empty / `git_rev` unset, because the note's
location and git revision live in the **ledger**, not in `EmbeddedChunk`. The WS3 fusion layer
fills `file_path` (= `LedgerEntry.location.relpath`) and `git_rev` from the `MetadataStore` by
`note_id` — one ledger lookup per distinct note in the result set, not per chunk, and with no
denormalized copy of location/git_rev that would drift on every commit.

### sqlite-vec specifics (`SqliteVecIndex`)

Vectors live in a `vec0` virtual table keyed by `chunk_id`, partitioned by `note_id`; a companion
table holds chunk text + heading breadcrumb for result assembly. Cosine distance on unit vectors
maps to a bounded similarity score via `cosine = 1 − d²/2`.

### Qdrant specifics (`QdrantIndex`)

A cosine collection holds one point per chunk. Qdrant point ids must be ints or UUIDs, so the
arbitrary-string `chunk_id` is mapped to a **deterministic UUIDv5** (same chunk_id → same point
id → idempotent overwrite); the original `chunk_id` is preserved in the payload along with
`note_id`, `ordinal`, `text`, and `heading_breadcrumb`. For tests, `location=":memory:"` runs
Qdrant's local in-memory mode with **no server**.

---

## 4. The operational store (`MetadataStore`)

`SqliteStore` and `PostgresStore` implement the same operational contract with identical
behaviour and SQL shape, differing only where the engines differ. It owns:

### 4.1 The consistency ledger

One row per note (the `ledger` table) records `content_hash` (the hash last committed to
markdown), `index_status`, `indexed_hash`, a monotonic `version`, the embedder model/dim, the
scope (case/project/chat), and the advisory lock columns. **A note's index is current iff
`index_status == indexed` and `indexed_hash == content_hash`.** Reconciliation walks these rows
and compares against disk; markdown always wins.

### 4.2 The write-path transaction

`async with store.transaction() as tx:` is the durability boundary of a write. Inside one
relational transaction the write path:

```python
async with store.transaction() as tx:
    await tx.upsert_ledger_entry(entry)          # new content_hash, version+1, status=pending
    await tx.record_location(entry.location)     # case/project/chat scope
    await tx.enqueue_reindex(note_id, content_hash)
# commit == durability boundary; the re-index is dispatched only after commit
```

`upsert_ledger_entry` enforces **optimistic concurrency**: the entry's `version` must be exactly
the successor of what is on disk (and `1` for a first write), or a `ConcurrencyError` is raised —
a competing write landed first. Lost updates are prevented by the lock + version, **never** by a
git merge. On Postgres the check uses `SELECT ... FOR UPDATE`; on SQLite the single serialized
connection provides the same guarantee.

### 4.3 Single-writer locking

An advisory **lease** per note (`acquire_lock` / `refresh_lock` / `release_lock`), held in the
relational tier — never via git. The lease carries an opaque `token` that must be presented to
release or refresh it (so one writer cannot release another's lock), and an `expires_at` TTL that
bounds the blast radius of a crashed holder. `reclaim_expired_locks` clears expired leases
(crashed writers) and is called by reconciliation at startup and periodically.

| Method | Raises |
| --- | --- |
| `acquire_lock` | `LockHeldError` if a live lease is held by another owner |
| `refresh_lock` / `release_lock` | `LockLostError` if the token is no longer valid / expired |

### 4.4 The re-index queue

`next_reindex_batch(limit)` claims pending jobs atomically so concurrent re-indexers never
double-process a note (Postgres uses `FOR UPDATE SKIP LOCKED`; SQLite claims inside its
transaction). `complete_reindex(note_id, content_hash)` removes the job once indexing succeeds.

Claims use a **visibility timeout** (`reindex_claim_ttl_seconds`, default 300s): a job is
re-claimable when it is unclaimed **or** its claim is older than the timeout. This is what
prevents permanent index drift — a job that **failed** (`run_once` records `index_status=failed`
and leaves the job on the queue) or whose worker **crashed** mid-process becomes re-claimable
when its lease expires, and is retried (the `attempts` counter advances each claim, so a poison
job is observable for a max-attempts/dead-letter policy upstream). Only `complete_reindex`
removes a job for good.

### 4.5 The keyword / BM25 leg

`keyword_search(query, *, filters, limit)` is the lexical half of hybrid retrieval — it recovers
exact-term matches (case names, citations) that dense vectors paraphrase away. It is built on
**SQLite FTS5** (`bm25()`) and **Postgres full-text** (`tsvector` + `ts_rank_cd`) respectively.

> **The FTS index is derived from markdown, like the vector index.** The write path never ships
> body text into the relational tier (`LedgerEntry` has no body, type, tags, or note timestamp).
> Instead the store is constructed with a **`data_root`** and reads each note's frontmatter
> (type/tags/created) and body from disk — refreshing a note's FTS row **only when its
> `content_hash` changes** (`note_meta.fts_hash`). This keeps markdown authoritative and gives a
> real, persisted FTS index (not an O(n) grep), with no contract change.

`refresh_fts(note_ids=None)` is the explicit entrypoint **WS1 reconciliation calls** on a
hash-mismatch or tombstone so the lexical index cannot drift; `keyword_search` also refreshes
lazily before querying. User query text is wrapped as FTS5 string literals (Postgres uses
`plainto_tsquery`), neutralizing query-operator injection. The metadata pre-filter
(case/project/chat/type/date, and AND-tags) is applied **relationally** in the same query, and
tombstoned notes are excluded. (Postgres builds the snippet with `ts_headline` over the stored
body, so server-form hits carry a real highlighted fragment like the SQLite `snippet()` path.)

### 4.6 Scope parity between the two legs

The dense and lexical legs must agree on scope or fusion could surface a note one leg would have
excluded. `keyword_search(filters=…)` applies the **full** `RetrievalFilter`
(case/project/chat + note_types + tags + date range). So does **`list_ledger_entries(scope=…)`**,
which is how the dense `note_ids` allowlist is resolved — it applies the *identical* predicates
(tenancy on the ledger; note_types/tags/created on the disk-derived `note_meta`, refreshing it
first when those dimensions are used). The result: the dense allowlist and the keyword leg
resolve to the **same** candidate set, so they cannot disagree on scope. Tenancy
(case/project/chat) alone already guarantees no cross-tenant leak; full parity also keeps the
relevance refinement (tags/type/date) consistent across both legs.

---

## 5. Concurrency models

| | Desktop (`SqliteStore` / `SqliteVecIndex`) | Server (`PostgresStore` / `QdrantIndex`) |
| --- | --- | --- |
| Connection | one apsw connection, **serialized** by an async lock | asyncpg **pool** |
| Transaction isolation | the connection is held exclusively for a transaction's duration | one pooled connection per transaction |
| Write-path version check | guaranteed by serialization | `SELECT ... FOR UPDATE` |
| Re-index claim | claim inside the transaction | `FOR UPDATE SKIP LOCKED` |

Both are correct for their setting: a single-process desktop app does not need a pool, and the
serialized model is the simplest thing that cannot corrupt. The server form gets genuine
multi-writer concurrency from Postgres.

### Why apsw on the desktop

The embedded backends use **apsw** rather than the stdlib `sqlite3`. sqlite-vec is a *loadable
extension*, and stdlib `sqlite3` on macOS is frequently built **without** `enable_load_extension`
— so it cannot load sqlite-vec at all. apsw bundles a modern SQLite (with FTS5 **and** extension
loading) so the embedded stores behave identically on a developer's machine and inside the
bundled `.dmg`. Both stores open the connection in WAL mode and may share one co-located file.

---

## 6. Testing

```bash
pip install 'terra[desktop]' 'terra[server]' pytest pytest-asyncio onnx
pytest tests/test_stores.py
```

The suite runs against **real embedded backends**:

- The embedder is exercised end-to-end against a real onnxruntime session using a **tiny
  synthetic ONNX model** + tokenizer built in-process — the full tokenize → run → pool →
  normalize pipeline, deterministically and offline (no 130 MB download).
- `SqliteStore` and `SqliteVecIndex` run against real apsw + sqlite-vec.
- `QdrantIndex` runs against Qdrant's **in-memory local mode** (`location=":memory:"`) — no
  server required.
- `PostgresStore` tests are **gated** on `TERRA_TEST_POSTGRES_DSN`; they skip when no test
  database is provided (set it to run them against a real Postgres).

All store code is `ruff` + `mypy --strict` clean.

---

## 7. Module map

| File | What it contains |
| --- | --- |
| `onnx_embedder.py` | `OnnxEmbedder`, pure pooling/normalization helpers, `EmbedderError`. |
| `embedded_vector.py` | `SqliteVecIndex` + the shared `AsyncApsw` async-SQLite helper. |
| `sqlite_store.py` | `SqliteStore`, the ledger schema, `_read_note_from_disk` (used by both stores). |
| `postgres_store.py` | `PostgresStore` (Postgres dialect of the same behaviour). |
| `qdrant_index.py` | `QdrantIndex`. |

See also: [architecture.md](architecture.md), [consistency-spec.md](consistency-spec.md),
[retrieval.md](retrieval.md), [note-schema.md](note-schema.md), and the interface contracts in
[`terra/core/interfaces.py`](../terra/core/interfaces.py).
