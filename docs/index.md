# Terra Documentation

**Terra** is a local-first, model-agnostic **memory + knowledge layer** for AI agent
systems. Markdown files on disk are the human- and agent-readable **source of truth**; a
vector index and a relational store sit beneath as derived/operational tiers. The same
storage-agnostic core ships two ways — a macOS desktop **`.dmg`** (embedded SQLite +
sqlite-vec + ONNX, no Docker) and a Docker **server** (Postgres + Qdrant) — with the
markdown-on-disk identical in both.

New here? Start with the [Quickstart](quickstart.md) to get Terra running, then follow the
reading order below.

---

## Reading order for a new company

1. **[README](../README.md)** — what Terra is, the three-tier philosophy, and what it is
   deliberately *not* (it does not replace your database or vector index).
2. **[Quickstart](quickstart.md)** — run both distributions locally: the desktop `.dmg`
   (double-click) and the Docker server (`docker compose up`).
3. **[Architecture](architecture.md)** — the big picture: the three tiers, the storage
   interfaces, and how a write and a search flow through the system.
4. **[Note Schema](note-schema.md)** + **[Note Format & Traversal](note-format.md)** — the
   data model you will actually inspect on disk: frontmatter fields, `[[note-id]]` links,
   the `cases → projects → chats` layout, and the traversal API.
5. **[Consistency Protocol](consistency-spec.md)** + **[Consistency Proof](consistency-proof.md)**
   — the hard problem (keeping markdown ↔ relational ↔ vector from drifting) and the
   crash/concurrency proof that it holds.
6. **[Index & Hybrid Retrieval](retrieval.md)** + **[Ingestion](ingestion.md)** — how
   memory is indexed and retrieved (dense + BM25 + RRF, with provenance) and how documents
   and images become indexable notes.
7. **[Storage Backends](storage.md)** + **[Engine Integration](integration.md)** — the two
   concrete backend sets behind the interfaces, and how `build_service` wires the core to a
   distribution.
8. **[API & SDK](api.md)** — the public HTTP API and SDK your agents connect to (Terra is
   the memory layer; agents/LLMs connect *to* it).
9. **[Desktop](desktop.md)** — the Tauri shell, bundled engine sidecar, and the macOS
   build/sign/notarize/`.dmg` pipeline.
10. **[Conventions](conventions.md)** + **[ADRs](adr/)** — coding conventions and the
    recorded architecture decisions, for anyone extending Terra.

---

## All documents

### Foundations
| Doc | What it covers |
| --- | --- |
| [architecture.md](architecture.md) | The three-tier design (markdown truth · relational ops · vector index), the `MetadataStore`/`VectorIndex` interfaces, and end-to-end data flow. |
| [conventions.md](conventions.md) | Project conventions: naming, frontmatter, error handling, testing, and docs style. |
| [adr/](adr/) | Architecture Decision Records (e.g. recording decisions; the embedded vector index choice). |

### Data model (the inspectable layer)
| Doc | What it covers |
| --- | --- |
| [note-schema.md](note-schema.md) | The note frontmatter + body schema, the `NoteType` taxonomy, and source references. |
| [note-format.md](note-format.md) | Markdown ↔ `Note` parse/serialize, `[[note-id]]` links + backlinks, the `cases → projects → chats` layout, and read-only traversal. |

### The hard problem (three-store consistency)
| Doc | What it covers |
| --- | --- |
| [consistency-spec.md](consistency-spec.md) | The write-consistency protocol: single-writer locking, the consistency ledger, atomic markdown write, and reconciliation. |
| [consistency-proof.md](consistency-proof.md) | The concurrency + crash test harness and its proof of zero corruption and bounded drift. |

### Memory in and out
| Doc | What it covers |
| --- | --- |
| [retrieval.md](retrieval.md) | The embedder, structure-aware (header-boundary) chunking, and dense + BM25 + Reciprocal Rank Fusion hybrid retrieval, behind the `VectorIndex` interface. |
| [ingestion.md](ingestion.md) | Documents/images → parse/OCR → a markdown note + a preserved binary reference → indexed. |

### Backends, wiring, and surface
| Doc | What it covers |
| --- | --- |
| [storage.md](storage.md) | The two backend sets: Postgres + Qdrant (server) and SQLite + sqlite-vec + ONNX (desktop), both behind the WS1 interfaces. |
| [integration.md](integration.md) | How `terra.core.service.build_service` assembles the engine for a distribution and serves it via FastAPI. |
| [api.md](api.md) | The public HTTP API + SDK and the reference agent integration adapter (model-agnostic). |
| [desktop.md](desktop.md) | The macOS desktop app: Tauri shell, bundled engine sidecar, and universal-binary sign/notarize/`.dmg` pipeline. |

---

## Definition of done (v0)

The end-to-end v0 DoD is exercised as one test, [`tests/test_e2e_dod.py`](../tests/test_e2e_dod.py):
create a case → project → chat, write and retrieve cross-linked markdown memories via hybrid
search **with provenance** (file path · note id · heading breadcrumb · git rev), and ingest a
document — all locally on the embedded stores. The Docker server form runs the *same* core
for multi-user on-prem and survives a concurrent-write stress test
([consistency-proof.md](consistency-proof.md)).
