# Engine integration (WS9)

This page explains how Terra's pieces are wired into one running engine — the
`build_service()` composition root, how a write becomes an indexed, retrievable,
auditable memory, and how ingestion preserves a binary while indexing its text.
It's written to be readable without having read every workstream.

---

## 1. The big picture

Terra is built from independent workstreams, each behind a narrow interface:

| Concern | Module | Workstream |
|---|---|---|
| Atomic write + consistency ledger + re-index queue | `terra.core.write_path.WritePath` | WS1 |
| Markdown layout & read-only traversal | `terra.core.layout`, `terra.core.traversal` | WS2 |
| Embedder, chunking, hybrid retrieval, re-index | `terra.index.*` | WS3 |
| Document/image ingestion | `terra.ingest.*` | WS4 |
| Storage backends (SQLite/sqlite-vec, Postgres/Qdrant) | `terra.stores.*` | WS5 |
| Public API + SDK + agent adapter | `terra.api.*` | WS6 |

**WS9 is the composition root that joins them.** `terra.core.service.build_service()`
constructs one of two distributions and returns a `TerraServiceImpl` that
satisfies the `terra.api.routes.TerraService` Protocol — the exact facade the
FastAPI app (WS6) calls. Nothing above the service knows which backend is in use;
nothing below it knows about HTTP.

```
HTTP (WS6 app/routes)
        │  TerraService Protocol
        ▼
TerraServiceImpl  ── writes ──▶ WS1 WritePath ──▶ markdown (truth) + ledger + re-index queue
   (WS9)          ── search ──▶ WS3 HybridRetriever ──▶ vector index + BM25 (RRF fused)
                  ── read   ──▶ WS2 traversal/layout ──▶ markdown files
                  ── ingest ──▶ WS4 IngestPipeline ──▶ assets/ binary + extracted-text note
                       stores: WS5 (SQLite+sqlite-vec | Postgres+Qdrant)
```

---

## 2. `build_service()`

```python
from terra.core.service import build_service

service = build_service(data_dir="~/TerraData", distribution="desktop")
# then, on the serving event loop:
await service.initialize()
```

Arguments (all optional; env fallbacks in parentheses):

- `data_dir` (`$TERRA_DATA_DIR`, default `~/.terra`) — root of the markdown tree
  and embedded stores.
- `distribution` (`$TERRA_DISTRIBUTION`, default `desktop`):
  - **desktop** → `SqliteStore` + `SqliteVecIndex` (one `terra.sqlite` file).
  - **server** → `PostgresStore` (`$TERRA_POSTGRES_DSN`) + `QdrantIndex`
    (`$TERRA_QDRANT_URL`, or an in-memory Qdrant if unset).
- `embedder` — override the embedder (mainly tests). By default uses an ONNX
  embedder when `$TERRA_EMBEDDER_DIR` is set, otherwise a deterministic
  `HashingEmbedder` so the engine runs without bundling model files. **The hash
  embedder is not semantic** — set `TERRA_EMBEDDER_DIR` to the real ONNX model
  for production-quality retrieval.

**Construction is synchronous and does no I/O.** Async store connections are
event-loop-bound, so opening them is deferred to `await service.initialize()`,
which the FastAPI app runs in its lifespan. `aclose()` releases them on shutdown.

The API wires this automatically: `terra.api.app.build_default_service(data_dir, distribution)`
calls `build_service`, and `python -m terra.api` (or `uvicorn --factory
terra.api.app:get_asgi_app`) constructs the app, whose lifespan calls
`initialize()`/`aclose()`.

---

## 3. The write path (how a memory is made)

`TerraServiceImpl.write_note()`:

1. Validates the chat scope exists.
2. Builds a `Note` (`Note.create`) — assigns a UUIDv7 id, computes the canonical
   `content_hash`, sets timestamps.
3. Calls `await WritePath.write_note(note, location, owner=...)` (WS1): atomically
   writes the markdown file (temp + rename), updates metadata + the consistency
   ledger in one transaction, and enqueues a re-index. Concurrency is resolved by
   WS1's single-writer advisory lock — never by git.
4. Calls `await Reindexer.reindex_note(note.id)` (WS3) so the note is searchable
   immediately (chunk → embed → upsert vectors → mark `indexed`).
5. Returns a `NoteView` = the canonical `Note` + its `NoteLocation` + `Provenance`
   (file path + git rev + heading breadcrumb), preserving auditability end-to-end.

`update_note()` is the same path with optimistic concurrency: pass
`expected_content_hash`; a mismatch raises `ConcurrencyError` → HTTP `409`.
`delete_note()` calls `WritePath.delete_note` (tombstone + purge vectors).

Reads (`get_note`, `list_notes`, `get_backlinks`) go through WS2 traversal over
the markdown files; `get_note` resolves a note id to its location via the ledger,
then reads the file (the source of truth).

---

## 4. Retrieval

`search()` maps the API `SearchRequest` to a `RetrievalFilter` (the metadata
pre-filter) and dispatches by mode:

- **hybrid** (default) → `HybridRetriever.search` (dense + BM25, RRF-fused).
- **keyword** → `MetadataStore.keyword_search` (BM25/FTS only).
- **dense** → embed the query, resolve the filter to an allowed note-id set
  relationally (the relational pre-filter is authoritative — hard filters
  collapse pure-ANN recall), then `VectorIndex.search(query_vector, note_ids=…)`,
  collapsing chunk hits to the best chunk per note.

Every result is a `SearchResult` carrying `Provenance` and `matched_channels`.

---

## 5. Ingestion (`terra.core.assets`)

`POST /ingest` (or `service.ingest`) preserves the original binary and indexes its
extracted text:

1. The **sync** WS4 `IngestPipeline` runs in a worker thread
   (`anyio.to_thread.run_sync`) — it parses/OCRs the file to text.
2. It calls `BinaryAssetWriter` (WS9), which:
   - **`store_binary`** — sanitizes the caller's filename (rejects `..`,
     separators, absolute paths — never trusted as a path), writes the bytes
     verbatim and atomically (temp + `os.replace`) under
     `cases/…/chats/<chat>/assets/`, never overwriting (identical bytes are
     reused; a name clash with different bytes gets a content-hash suffix), and
     returns a `BinaryRef` pinned by sha256.
   - **`write_note`** — builds the extracted-text note (with a `SourceRef` to the
     preserved binary) and writes it through the **async** `WritePath`, bridging
     sync→async via `anyio.from_thread.run`.
3. Back on the event loop, the new note is re-indexed and returned as a `NoteView`.

Unsupported/empty/unextractable files raise WS4 errors mapped to HTTP `422`
(`invalid_request`) — never a 5xx.

So the original is always recoverable, the extracted text is searchable, and the
note traces back to the exact bytes it came from.

---

## 6. Errors

The service raises the engine's own error types, which the API maps to HTTP:

| Raised | HTTP | Code |
|---|---|---|
| `ResourceNotFoundError` (scope) / `NoteNotFoundError` | 404 | `not_found` |
| `ConcurrencyError` | 409 | `conflict` |
| `LockHeldError` | 423 | `note_locked` |
| `InvalidRequestError` (bad/unsupported ingest) | 422 | `invalid_request` |
| `StoreError` / unexpected | 5xx | generic message, full detail logged server-side |

---

## 7. Tests

`tests/test_service_integration.py` runs the **real** engine (SQLite + sqlite-vec
+ hashing embedder) behind the FastAPI app over a temp data dir, and proves the
v0 goal end-to-end: create case→project→chat, write + retrieve a note with
provenance, traverse backlinks, all three search modes, and ingest a binary
(original preserved under `assets/`, extracted text retrievable).

```bash
pip install 'terra[desktop]'     # apsw + sqlite-vec for the embedded backend
pytest tests/test_service_integration.py
```
