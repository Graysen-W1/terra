<!-- Logo: a hibiscus — looping stems passing flowers along = clean agent-to-agent memory handoff. -->

# Terra

**A local-first, model-agnostic memory + knowledge layer for AI agent systems.**

Terra makes **Markdown the human- and agent-readable source of truth**, with a vector index and a
relational store as *derived / operational* tiers beneath it. It is the "ground" (terra = earth)
agents stand on — the clean substrate over which multiple agents hand memory to one another.

Terra is **not** a database replacement. It is the inspectable, sovereign, git-auditable layer
*on top of* a database and a vector index — each tier doing what it is good at.

---

## The three tiers

| Tier | Role | Authority |
|------|------|-----------|
| **Markdown files** | What an agent "remembers": cross-linked atomic notes with YAML frontmatter. Human-readable, git-versioned, diffable. | **Source of truth.** |
| **Vector index** | Derived semantic index over the markdown (dense embeddings of structure-aware chunks). | Derived — always rebuildable from markdown. |
| **Relational store** | Metadata, auth/tenancy, concurrency control (advisory locks), the consistency ledger, and exact queries / keyword (BM25) search. | Operational — owns joins, filters, and consistency bookkeeping. |

If the vector index or the relational store is lost, Terra rebuilds both from the markdown.
The reverse is never true: **no tier other than markdown is ever the source of truth.**

## Why it matters

- **Auditability is the moat.** Every memory is a named file with full git history; every retrieval
  is explainable and traceable to a *file + git revision + note id + heading breadcrumb*.
- **Local-first / on-prem / sovereign.** Runs entirely on the customer's machine. No data leaves the
  network. The embedder is local and pluggable; agents/LLMs connect *to* Terra — Terra never runs them.
- **Simple and customizable.** A small, legible core. A new company can stand it up and adapt it
  without reading the whole codebase.

## Honest scope

Terra delegates concurrency, relational queries, and scale retrieval to the operational and index
tiers. We do **not** claim "a markdown database that scales to millions of concurrent writes." The
value is **inspectable + sovereign + git-auditable agent memory** — not a single magic multiplier.
See [`docs/architecture.md`](docs/architecture.md) for the evidence-based rationale.

---

## Data model

```
cases/<case>/projects/<project>/chats/<chat>/
                                            ├── <note-id>.md      # atomic, cross-linked notes
                                            ├── memory/           # distilled saved memories
                                            └── assets/           # binaries (images/PDFs), referenced by link
```

Each note is an atomic markdown file (Zettelkasten style) with YAML frontmatter
(`id, type, created, updated, tags, links[], source_refs, content_hash`) and a markdown body.
Notes link by id with `[[note-id]]`, bidirectionally. See [`docs/note-schema.md`](docs/note-schema.md).

## The hard problem (solved first)

**Three-store write consistency.** Markdown ↔ relational ↔ vector must not drift. All writes go
through Terra's service behind a single-writer-per-note advisory lock; the markdown file is written
atomically (temp + rename), metadata and a consistency ledger are updated in one transaction, and a
re-index is enqueued. A reconciliation job detects and repairs drift, always treating markdown as
authoritative. Git is the **audit trail**, never the concurrency primitive. Full protocol:
[`docs/consistency-spec.md`](docs/consistency-spec.md).

## Storage-agnostic core, two distributions

The engine talks to storage only through the `MetadataStore` and `VectorIndex` interfaces
([`terra/core/interfaces.py`](terra/core/interfaces.py)), so the **same core** ships two ways:

- **Terra Desktop (`.dmg`)** — single-user macOS app. Embedded stores (SQLite + an embedded vector
  index such as sqlite-vec or LanceDB) + an ONNX embedder. No servers, no Docker, double-click to run.
- **Terra Server (Docker)** — multi-user on-prem. Postgres + Qdrant. See
  [`docker-compose.yml`](docker-compose.yml).

Markdown-on-disk is identical in both.

## Repository layout

```
terra/core      model, write path, consistency protocol, storage interfaces
terra/index     embedder, structure-aware chunking, hybrid retrieval (dense + BM25 + RRF)
terra/ingest    documents/images -> parse/OCR -> markdown note + binary ref
terra/api       FastAPI app + typed SDK
terra/stores    Postgres/Qdrant (server) + SQLite/embedded (desktop) implementations
desktop/        Tauri app + macOS build/sign/notarize/.dmg pipeline
docs/           architecture, API, note schema, consistency spec, ADRs, conventions
tests/          unit, integration, and the concurrency/crash test harness
```

## Development

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + dev tooling
pip install -e ".[dev,server]"   # + Postgres/Qdrant backends
ruff check . && mypy terra && pytest
```

## Documentation

- [Architecture](docs/architecture.md)
- [Note schema](docs/note-schema.md)
- [Consistency protocol](docs/consistency-spec.md)
- [Conventions](docs/conventions.md) — naming, frontmatter, error handling, testing, docs style
- [Architecture Decision Records](docs/adr/)

> **Status:** v0 under active development. The Phase-0 interface contracts in `terra/core` are the
> shared foundation; all workstreams build behind them.
