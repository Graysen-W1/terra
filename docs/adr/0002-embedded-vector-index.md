# ADR-0002: sqlite-vec for the embedded (desktop) vector index

- **Status:** Accepted
- **Date:** 2026-06-17
- **Deciders:** Terra core team (Phase 0), per Coordinator decision
- **Relates to:** [ADR-0001](0001-record-architecture-decisions.md), `terra/core/interfaces.py` (`VectorIndex`)

## Context

Terra ships the same storage-agnostic core in two forms (see
[`../architecture.md`](../architecture.md) §3). The **server** form uses Qdrant for the
vector tier — a decided part of the stack. The **desktop** (`.dmg`) form needs an *embedded*
vector index: no extra process, no Docker, double-click to run, and lean enough to bundle and
notarize. The mission named two candidates: **sqlite-vec** or **LanceDB**.

Both implement the `VectorIndex` interface, so the choice is reversible and isolated behind
the seam. The deciding factors are operational simplicity, sovereignty/backup story, bundle
size, and how cleanly it co-locates with the embedded operational store (SQLite + FTS5).

## Decision

Use **sqlite-vec** for the desktop/embedded `VectorIndex`.

Rationale:

- **One file to rule them all.** sqlite-vec is a SQLite extension, so the vector index lives
  in the **same SQLite database file** as the operational store and FTS5 keyword index. One
  file to back up, version, and ship in the `.dmg` — the simplest possible sovereignty story
  for a single-user, local-first product.
- **No extra process or daemon.** It loads in-process; nothing to supervise, no port, no
  container. That matches "double-click to run."
- **Lean.** A small native extension, consistent with the no-torch, ONNX-only embedder
  decision that keeps the download small.
- **Reversible.** Hidden behind the `VectorIndex` interface; swapping to LanceDB later (or
  for a specific deployment) touches only `terra/stores`, never the core.

The **server** form continues to use **Qdrant** (multi-user, on-prem, scales independently).
Markdown-on-disk is identical in both forms; only the derived index backend differs.

## Consequences

- **Positive:** trivial backup/restore and shipping for desktop (copy one file); no runtime
  dependencies beyond the embedder; a clean single-store mental model for single users.
- **Negative / risks:** sqlite-vec is younger and less battle-tested at large scale than
  Qdrant — acceptable because the desktop form is **single-user** and the index is **always
  rebuildable from markdown** (a corrupt or lost index is recovered by reconciliation, never
  a data-loss event). If a desktop deployment ever outgrows it, the interface seam makes the
  migration a backend swap, not a rewrite.
- **Follow-up:** WS5 implements `SqliteVecVectorIndex` behind `VectorIndex`; WS1's
  reconciliation must be able to fully rebuild it from the markdown tree (per
  [`../consistency-spec.md`](../consistency-spec.md) §4).
