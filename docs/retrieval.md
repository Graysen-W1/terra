# Terra Index & Hybrid Retrieval (WS3)

This document specifies the **index tier**: how Terra turns the markdown source of truth into
a queryable, provenance-bearing retrieval system, and how it keeps that index rebuildable. It
is the contract for the WS3 modules:

| Module | Responsibility |
| --- | --- |
| `terra/index/chunking.py` | Structure-aware chunking of a note body on markdown ATX headers. |
| `terra/index/embedder.py` | The `Embedder` protocol + a dependency-free fallback. The production ONNX embedder (WS5) plugs in here. |
| `terra/index/retrieval.py` | Hybrid retrieval: dense + BM25, fused with Reciprocal Rank Fusion (RRF). |
| `terra/index/reindex.py` | The re-index pipeline that (re)builds the vector index from markdown. |

> **The index is derived, never the source.** Everything here is regenerable from the markdown
> tree. The index tier never writes markdown or the relational store directly — **all store
> mutations go through the WS1 write path** ([consistency-spec.md](consistency-spec.md)). WS3
> only reads notes (via an injected loader) and writes the *derived* vector index behind the
> [`VectorIndex`](../terra/core/interfaces.py) interface.

---

## 1. Why three signals, not one

Terra retrieves over three signals, each doing what it is good at. No single one wins
everywhere (see [`Terra_Research.md`](../Terra_Research.md) for the benchmark evidence):

1. **Dense vectors** (the `VectorIndex`) catch *semantic* matches — paraphrase and synonym —
   that keyword search misses. They are weak on exact terms and out-of-domain text.
2. **Lexical / BM25** (the `MetadataStore` full-text leg) catches *exact terms* — case names,
   statute cites, docket numbers — that dense vectors paraphrase away. Hybrid (dense + lexical)
   beats either leg alone by 5–18% on exactly the exact-citation / out-of-domain text Terra
   targets.
3. **Metadata pre-filter** (case / project / chat / tags / type / date) restricts retrieval to
   the caller's scope *before* ranking, both for relevance and for tenancy isolation.

The honest caveat baked into the defaults: the structure-aware-chunking advantage is
concentrated at the **top** of the ranking and can invert at large K. So retrieval keeps K
**modest** and relies on small-to-big expansion (a precise child hit → its note) rather than
flooding the model with chunks.

---

## 2. Structure-aware chunking

`chunk_markdown(text, *, note_id, max_chars=1200, overlap=100) -> list[Chunk]`

Markdown gives free, deterministic, semantically meaningful chunk boundaries: ATX headers
(`#` … `######`). The chunker splits on those rather than a blind fixed window.

- **Atomic, header-scoped chunks.** Each chunk is the body *directly under* one header; its
  descendants form their own chunks. Chunks stay small and precise.
- **Breadcrumbs carry level.** Every chunk records its `heading_breadcrumb` — the trail of
  ancestor headers *with their markers*, outermost first, e.g. `["# Case", "## Background",
  "### Findings"]`. This travels all the way into retrieval provenance, so a result is
  traceable to an exact heading. Header level is implicit in the markers.
- **Small-to-big.** A chunk's `note_id` links it back to its whole note; the retriever surfaces
  the precise child chunk and the caller can expand to the note for the model to read.
- **Code-fence safe.** A `#` inside a fenced code block (```` ``` ```` / `~~~`) is never treated
  as a header, and the chunker never splits inside a fenced block.
- **Oversized sections** (a single header's body over `max_chars`) are split on paragraph
  boundaries, then hard-windowed with `overlap`, *without crossing header boundaries*.
- **Preamble** before the first header becomes one chunk with an empty breadcrumb.

The chunker is a **pure function** of the markdown body — it owns nothing, mutates nothing, and
produces the canonical [`Chunk`](../terra/core/models.py) the vector index embeds.

`max_chars=1200` (~300 tokens at ~4 chars/token) keeps children well under the
`bge-small-en-v1.5` 512-token limit and keeps them precise.

---

## 3. The embedder seam

Terra is model-agnostic and local-first, so the index tier depends only on a tiny protocol:

```python
class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...     # recorded in the ledger; a change forces re-index
    @property
    def dim(self) -> int: ...          # vector width; must match VectorIndex.embedding_dim
    def embed_documents(self, texts) -> list[list[float]]: ...   # for indexing
    def embed_query(self, text) -> list[float]: ...              # for retrieval
```

- Implementations return **L2-normalised** vectors (so a dot product is cosine similarity).
- `embed_documents` / `embed_query` are separate so asymmetric models (e.g. bge's
  instruction-prefixed queries) can specialise.
- The **production embedder** is `bge-small-en-v1.5` (384-dim) via ONNX Runtime — **no torch**,
  to keep the desktop `.dmg` lean. It lives in the storage tier (WS5) and is injected here.
- `HashingEmbedder` is a deterministic, dependency-free **fallback** for tests and offline
  tooling. It is **not semantic** — never ship it as the production embedder. Its `model_id`
  encodes its width so the ledger never silently mixes incompatible indexes.

---

## 4. Hybrid retrieval

```python
retriever = HybridRetriever(vector_index, metadata_store, embedder, rrf_k=60)
results = await retriever.search(query, *, filters=None, limit=10, per_channel_limit=20)
```

The retriever is storage-agnostic — it depends only on the abstract `VectorIndex`,
`MetadataStore`, and `Embedder` — so the identical code serves the embedded desktop build and
the Postgres+Qdrant server build. Steps:

1. **Validate.** Reject a blank query; require `limit, per_channel_limit ≥ 1`; assert the
   embedder dim equals the index dim (a mismatch is a config error — the index must be rebuilt).
2. **Resolve scope (Option A).** If `filters` is given, resolve it to the **allowlist of note
   ids** via `MetadataStore.list_ledger_entries(scope=filters)`. The **relational tier is the
   single, authoritative source of scope** — the vector index does *not* store or enforce scope
   (that would be a second source of scope truth: drift, and a cross-tenant leak risk).
3. **Dense leg.** Embed the query and call `VectorIndex.search(query_vector, note_ids=allowlist,
   limit=per_channel_limit)`. The allowlist binds the KNN to in-scope notes. An unscoped query
   passes `note_ids=None` (whole index); an empty scope skips the ANN call entirely.
4. **Lexical leg.** Call `MetadataStore.keyword_search(query, filters=filters,
   limit=per_channel_limit)`, which applies the same filter relationally.
5. **Fuse** the two legs with RRF and return note-level `SearchResult`s, best first.

> **Security note.** Scope is enforced relationally *before* ranking in **both** legs. Skipping
> the relational resolve would let dense KNN leak cross-tenant chunks — so the allowlist resolve
> is mandatory, not an optimisation.

### Reciprocal Rank Fusion (RRF)

RRF is rank-based and scale-free, so we never reconcile a cosine score against a BM25 score:

```
fused_score(note) = Σ_channel  weight_channel / (k + rank_channel(note))      # rank is 1-based
```

- `k = 60` (`DEFAULT_RRF_K`) — the original Cormack et al. value and the de-facto default across
  Elastic/Qdrant/Weaviate. Larger `k` flattens the contribution of top ranks; smaller sharpens.
- A note present in **both** legs is rewarded over a one-leg spike — the core hybrid benefit.
- Dense hits are chunk-level; they are collapsed to **one best chunk per note** first, so a
  note's dense rank is the rank of its best chunk.
- Optional per-channel `dense_weight` / `keyword_weight` allow tuned linear weighting (a tuned
  combination can beat plain RRF; defaults are equal weights).

`reciprocal_rank_fusion(...)` and `fuse_dense_and_keyword(...)` are **pure functions** (no I/O),
so the fusion logic is unit-testable in isolation.

### Provenance on every result

Auditability is the moat: a result is only trustworthy if you can point at exactly where it came
from. Every `SearchResult` carries a [`Provenance`](../terra/core/models.py):

- `note_id`, `file_path` (repo/data-root-relative markdown path),
- `git_rev` (commit the chunk was indexed from),
- `heading_breadcrumb`, `chunk_id`.

Fusion prefers the **dense chunk's** provenance (it carries the heading breadcrumb and chunk id);
a note that matched only lexically uses the keyword leg's provenance. `matched_channels` records
which legs contributed, so a user can see *why* a note surfaced.

**Ledger enrichment of `file_path` + `git_rev`.** The vector index *cannot* supply these:
`upsert_note_chunks` only receives the note id and chunks, and storing a note's path/commit in the
index would drift on every git commit. So after fusion the retriever fills `file_path =
ledger.location.relpath` and `git_rev = ledger.git_rev` from the **consistency ledger** (the
authoritative source), via one `MetadataStore.get_ledger_entry` per *distinct* note (results are
already note-level, so one read per result — never per chunk). A note with no ledger row keeps its
existing provenance rather than failing the query.

---

## 5. The re-index pipeline

```python
reindexer = Reindexer(vector_index, metadata_store, embedder, note_loader)
await reindexer.reindex_note(note_id)      # one note
await reindexer.run_once(batch_limit=32)   # drain the re-index queue
await reindexer.rebuild_all()              # full rebuild from markdown
```

The vector index is a derived, rebuildable shadow of the markdown. This is the single path that
(re)builds it:

```
markdown note  →  structure-aware chunks  →  embeddings  →  VectorIndex.upsert_note_chunks
                                                          →  ledger: index_status = indexed
```

It is driven by the **consistency ledger** and **re-index queue** owned by the `MetadataStore`
(WS1). The write path commits the markdown file + ledger row (`index_status=pending`) in one
transaction and *then* enqueues a re-index job; this pipeline consumes that queue.

- **Markdown wins.** `reindex_note` reads the *current* note from disk via the injected
  `NoteLoader` (the seam to WS1/WS2 — the index tier never touches the filesystem itself), so a
  note whose body advanced since the job was enqueued is indexed at its latest content and
  `indexed_hash` is set to that latest hash.
- **Idempotent.** `upsert_note_chunks` replaces *all* of a note's chunks (delete-then-insert by
  `note_id`), so re-running a job after a crash converges rather than duplicating.
- **No silent failures.** Any failure transitions the note to `failed` with the error recorded
  in the ledger and returns a `failed` result; the batch continues. A missing markdown file
  (ledger row live, file gone) is surfaced as `failed` — deletion/tombstoning is reconciliation's
  job, which also purges vectors. A true misconfiguration (embedder/index dim mismatch) raises
  rather than being swallowed per note.
- **Crash safety.** Because the ledger — not this pipeline — is the durability boundary, a crash
  mid-reindex can at worst leave a note `pending`/`stale`/`failed`; it can never leave a vector
  hit pointing at a note that was never durable.
- **`rebuild_all`** clears the index and re-indexes every non-tombstoned ledger row — the
  operational proof that the index tier is disposable and fully rebuildable from markdown (used
  for embedder swaps, dimension changes, or recovery from a corrupt index).

---

## 6. What WS3 depends on (and does not own)

WS3 builds entirely **behind the Phase-0 contracts** and owns none of them:

- `terra.core.models` — `Chunk`, `EmbeddedChunk`, `Provenance`, `RetrievalFilter`, `ScoredChunk`,
  `SearchResult`, `LedgerEntry`, `IndexStatus`, `ReindexJob`, `Note`.
- `terra.core.interfaces` — `VectorIndex` (dense leg + upsert), `MetadataStore` (keyword leg +
  ledger + queue).
- Injected `Embedder` (WS5) and `NoteLoader` (WS1/WS2).

A contract change request (e.g. a new method or field) goes through the Coordinator — WS3 never
forks `terra/core`.

---

## 7. Testing

`tests/test_retrieval.py` covers the tier end-to-end with in-memory fakes of the storage
interfaces (no external services), so it runs identically in CI and offline:

- **Chunking** — nesting/breadcrumbs, code-fence safety, oversized splitting, determinism,
  preamble handling.
- **Embedder** — protocol conformance, unit-norm output, determinism, similarity sanity.
- **RRF & fusion** — cross-channel agreement, weights, provenance preference, limit/determinism.
- **HybridRetriever** — scope→allowlist resolution (Option A), unscoped whole-index search,
  empty-scope short-circuit, dim-mismatch and blank-query guards.
- **Reindexer** — chunk→embed→upsert→`indexed`, missing-markdown and upsert-failure handling,
  queue completion only for successes, `rebuild_all` clear+skip-tombstones.

All WS3 code is `ruff` clean and `mypy --strict` clean.
