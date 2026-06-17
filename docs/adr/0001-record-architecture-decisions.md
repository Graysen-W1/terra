# ADR-0001: Record architecture decisions

- **Status:** Accepted
- **Date:** 2026-06-17
- **Deciders:** Terra core team (Phase 0)

## Context

Terra is built by multiple parallel workstreams against a shared core. Decisions about the
data model, storage seam, and consistency protocol have long-lived consequences and are easy
to relitigate or forget the rationale for. We need a lightweight, durable record of *why*
significant choices were made, readable by a new contributor or a new company adopting Terra.

## Decision

We use **Architecture Decision Records (ADRs)** — one short markdown file per significant
decision, stored in `docs/adr/`, numbered sequentially (`NNNN-kebab-title.md`).

Each ADR has: **Status** (`Proposed` → `Accepted` → `Superseded`), **Date**, **Deciders**,
**Context** (the forces at play), **Decision** (what we chose), and **Consequences** (what
follows, good and bad).

Conventions:

- One decision per file. Keep it short.
- ADRs are **immutable once `Accepted`**. To change a decision, write a new ADR that
  supersedes the old one and update the old one's status to `Superseded by ADR-XXXX`. Never
  rewrite history — the trail itself is part of Terra's auditability ethos.
- Record a decision as an ADR when it is significant, costly to reverse, or likely to be
  questioned later (storage choices, the consistency protocol, schema shape, packaging).

## Consequences

- **Positive:** the rationale behind the architecture is discoverable and durable; new
  contributors onboard faster; debates don't reopen without new information. The ADR log
  mirrors the "auditability is the moat" principle at the project level.
- **Negative:** a small, ongoing documentation cost. Mitigated by keeping ADRs short and only
  recording decisions that matter.

## References

- Michael Nygard, "Documenting Architecture Decisions" (2011).
- [`../conventions.md`](../conventions.md) §9.
