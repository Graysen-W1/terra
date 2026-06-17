# Terra Architecture

> Read this first. It explains *what* Terra is, *why* it is built from three tiers, and
> *how* the pieces fit — enough that a new contributor can find their workstream and a new
> company can stand Terra up without reading the whole codebase.

## 1. What Terra is

Terra is a **local-first, model-agnostic memory + knowledge layer for AI agents.** Agents
read and write *memories*; Terra stores them so they are inspectable, sovereign, and
auditable. Terra does **not** run models — agents (Claude, a local model on vLLM, CrewAI,
anything) connect *to* Terra over its API.

Terra is **not a database replacement.** It is the legible, git-auditable layer *on top of*
a database and a vector index. Each of its three tiers does the one thing it is best at.

## 2. The three tiers

```
            ┌─────────────────────────────────────────────────────────┐
  agents ─▶ │  Terra service (all writes go through here, behind locks) │
            └───────────────┬─────────────────┬─────────────────┬──────┘
                            ▼                 ▼                 ▼
                   ┌─────────────────┐ ┌──────────────┐ ┌────────────────┐
                   │  MARKDOWN files │ │  RELATIONAL  │ │  VECTOR INDEX  │
                   │  SOURCE OF TRUTH│ │  operational │ │    derived     │
                   │  git-versioned  │ │  ops/ledger  │ │  rebuildable   │
                   └─────────────────┘ └──────────────┘ └────────────────┘
                       authoritative      Postgres /        Qdrant /
                                          SQLite+FTS5     sqlite-vec
```

| Tier | Holds | Authority | Server backend | Desktop backend |
|------|-------|-----------|----------------|-----------------|
| **Markdown** | Cross-linked atomic notes (frontmatter + body). | **Source of truth.** | files on disk | files on disk |
| **Relational** | Metadata, scope/tenancy, auth, advisory locks, the **consistency ledger**, the re-index queue, BM25/FTS. | Operational. | Postgres | SQLite (+ FTS5) |
| **Vector** | Dense embeddings of structure-aware chunks. | Derived — rebuildable. | Qdrant | sqlite-vec |

**The cardinal rule:** markdown is the only source of truth. The relational store and the
vector index are *always* regenerable from the markdown tree. If either is lost or corrupt,
reconciliation rebuilds it. The reverse never happens.

### Why three tiers (the evidence)

Each tier earns its place; none is a magic multiplier (see `knowledge/Terra_Research.md`):

- **Markdown for agent-facing memory.** Forcing JSON output measurably degrades LLM
  reasoning (peer-reviewed drops of 26–63 points on GSM8K); markdown is the model's
  training-native register and 16–40% more token-efficient than JSON for prose. It is also
  human-readable and diffable — the basis of the auditability moat.
- **Relational store for what filesystems can't do.** Filesystems have no transactions,
  joins, or tenant isolation, and concurrent writes can silently corrupt shared files.
  Postgres/SQLite owns ACID concurrency control, the exact filter (`case → project → chat →
  tags → date`), and the consistency ledger.
- **Vector index for semantic recall.** Plain `grep` over markdown is an O(n) scan that
  breaks on paraphrase. The vector tier owns similarity search; the relational tier owns
  exact filtering (pushing hard filters into a pure-ANN index collapses its recall).

Hybrid retrieval fuses all three (see §5), because each leg recovers what the others miss.

## 3. Storage-agnostic core, two distributions

The engine touches storage **only** through `MetadataStore` and `VectorIndex`
(`terra/core/interfaces.py`). Nothing in `terra/core` imports a concrete backend; backends
are injected by configuration. This single seam is what lets the *same core* ship two ways:

- **Terra Desktop (`.dmg`)** — single-user macOS app. Embedded SQLite (ops + FTS5) +
  sqlite-vec (vector) + a bundled ONNX embedder. No servers, no Docker, double-click to run.
  One co-located database file is the entire operational + index state — trivial to back up,
  version, and ship.
- **Terra Server (Docker)** — multi-user on-prem. Postgres + Qdrant via `docker-compose.yml`.

Markdown-on-disk is byte-identical in both. See ADR-0002 for the embedded-vector choice.

## 4. Data model and folder layout

```
<data-root>/cases/<case>/projects/<project>/chats/<chat>/
    <note-id>.md          # atomic, cross-linked notes (Zettelkasten style)
    memory/               # distilled saved memories for this chat
    assets/               # binaries (images, PDFs), referenced by link
```

A **note** is one markdown file: YAML frontmatter (`id, type, created, updated, tags,
links[], source_refs, content_hash`) + a markdown body. Notes link by id (`[[note-id]]`),
bidirectionally. Agents recover prior context by **traversing notes**, not by replaying raw
transcripts. Ingested documents/images are stored verbatim in `assets/` and a `document`
note captures their extracted text + a `SourceRef` back to the binary, so content is
indexable while the original is preserved. Full schema: [`note-schema.md`](note-schema.md).

## 5. Retrieval (RAG) path

Hybrid, with provenance end-to-end:

1. **Metadata pre-filter** (relational): restrict candidates by `case/project/chat/tags/
   type/date` — also the tenancy boundary. (`RetrievalFilter`.)
2. **Dense leg** (vector index): top-k by embedding similarity over structure-aware chunks.
3. **Lexical leg** (relational BM25/FTS): top-k by keyword — recovers exact terms (names,
   citations, ids) that vectors paraphrase away.
4. **Fusion**: Reciprocal Rank Fusion combines the two rankings.
5. **Provenance**: every `SearchResult` carries `file_path + git_rev + note_id + heading
   breadcrumb`, so any retrieval is explainable and traceable.

Chunking is **structure-aware** — markdown headers/sections are the boundaries, so the
heading breadcrumb is always recoverable. (WS3.)

## 6. The write path and consistency (the hard problem)

All writes go through the Terra service behind a **single-writer-per-note advisory lock**.
The markdown file is written atomically (temp + `fsync` + `rename` + dir `fsync`); metadata
and the **consistency ledger** are updated in **one relational transaction** (the durability
boundary); the re-index is enqueued *after* commit. A reconciliation job detects and repairs
drift, always treating markdown as authoritative. **Git is the audit trail, never the
concurrency primitive.** This is the make-or-break problem and is specified in full in
[`consistency-spec.md`](consistency-spec.md).

## 7. Component map (workstreams)

| Path | Owns | WS |
|------|------|----|
| `terra/core` | data model, write path, consistency protocol, storage interfaces | WS1 + Phase 0 |
| `terra/index` | embedder, structure-aware chunking, dense + BM25 + RRF hybrid retrieval | WS3 |
| `terra/ingest` | documents/images → parse/OCR → markdown note + binary ref | WS4 |
| `terra/api` | FastAPI app + typed SDK; reference agent adapter | WS6 |
| `terra/stores` | Postgres+Qdrant and SQLite+sqlite-vec implementations of the interfaces | WS5 |
| `desktop/` | Tauri app + macOS build/sign/notarize/.dmg pipeline | WS7 |
| `docs/`, `tests/` | docs + end-to-end tests + the consistency proof | WS8 |

**Dependency rule:** dependencies point inward. `terra/core` depends on nothing else in
Terra. Everything depends on `terra/core`'s contracts; no other module depends on a concrete
store except through the interfaces.

## 8. Non-goals (honest scope)

- Terra is **not** a database and does **not** claim infinite-scale concurrent writes. It
  delegates concurrency/relational/scale-retrieval to the operational and index tiers.
- No tier other than markdown is ever the source of truth.
- No cloud/SaaS dependency in the core runtime.
- No LLM bundled in the desktop app — only the ONNX embedder. Agents connect to Terra.
- We do not overclaim performance. The value is auditable, sovereign, composable memory.

## 9. Where to go next

- Note format: [`note-schema.md`](note-schema.md)
- Consistency protocol (read before touching the write path): [`consistency-spec.md`](consistency-spec.md)
- Conventions (naming, errors, testing, docs): [`conventions.md`](conventions.md)
- Decisions: [`adr/`](adr/)
