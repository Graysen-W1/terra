# Conventions

> The shared rules that keep a multi-workstream codebase legible and collision-free. Favor a
> small, legible core over cleverness — a new company should adapt Terra without reading all
> of it.

## 1. The shared interface is sacred

The Phase-0 contracts are the seam everyone builds against:

- the note schema (`terra/core/models.py` + [`note-schema.md`](note-schema.md)),
- the storage interfaces (`terra/core/interfaces.py`: `MetadataStore`, `VectorIndex`),
- the consistency protocol ([`consistency-spec.md`](consistency-spec.md)).

**No workstream changes any of these without updating the spec doc + the model and flagging
the other workstreams (via the Coordinator).** Build behind the interfaces; if you need a
new method or field, request it — don't fork the contract.

## 2. File ownership

Each workstream owns a disjoint set of files (no overlaps). Only modify files you own; need
another file changed? Request it through the Coordinator. `pyproject.toml` has a **single
owner** — request new dependencies through the Coordinator rather than editing it, to avoid
merge contention. Work on the current branch; never create branches or force-push.

## 3. Layout & dependency direction

```
terra/core      contracts + write path + consistency      (depends on nothing else in terra)
terra/index     embedder, chunking, hybrid retrieval       (depends on core)
terra/ingest    parse/OCR -> note                          (depends on core)
terra/stores    concrete MetadataStore/VectorIndex impls   (depends on core)
terra/api       FastAPI + SDK                              (depends on core, wires the rest)
```

**Dependencies point inward.** Nothing in `terra/core` imports a concrete backend, the API
layer, or any workstream module. Backends are injected via configuration.

## 4. Python style

- **Python 3.12+.** Modern typing: `X | None`, `list[str]`, `from __future__ import
  annotations` at the top of every module.
- **Fully typed.** `mypy --strict` must pass. Public functions, classes, and interfaces have
  docstrings; document the *why* for non-obvious decisions inline.
- **Pydantic v2** for all data crossing a boundary (API, storage, frontmatter). Models are
  strict (`extra="forbid"`) so malformed data fails loudly.
- **Async core.** Engine and storage interfaces are `async`. Don't block the event loop; use
  `anyio` for file IO where it matters on the write path.
- **Naming:** `snake_case` functions/vars, `PascalCase` classes, `UPPER_SNAKE` constants,
  modules `snake_case.py`. Names say what a thing *is*, not how it's stored.
- **Formatting/lint:** `ruff` (line length 100, rule set in `pyproject.toml`). Run
  `ruff check . && ruff format .` before committing.

## 5. Error handling — no silent failures

- Raise from the Terra exception hierarchy (`terra/core/interfaces.py`): `TerraError` base,
  then `StoreError`, `LockHeldError`, `LockLostError`, `NoteNotFoundError`,
  `ConcurrencyError`. Add new specific subclasses rather than raising bare `Exception`.
- A write either reaches the durability boundary (§ consistency-spec) or raises. Never
  swallow an exception to "keep going"; never return a partial success silently.
- Don't log secrets, tokens, or note bodies at info level. Validate all external input
  (paths, ids, query strings) at the boundary — guard against path traversal, injection, and
  oversized payloads (OWASP). Use parameterized queries only.

## 6. Testing — test-driven, CI green

- Write the failing test first, then the minimum code to pass it. Every new public behavior
  has a test. `pytest` + `pytest-asyncio` (asyncio mode is auto); property-based tests via
  `hypothesis` for the consistency protocol.
- Tests live in `tests/` mirroring the package layout; the crash/concurrency harness lives in
  `tests/harness/`.
- **Before finishing any change**, run the full gate locally and keep it green:
  ```bash
  ruff check . && ruff format --check . && mypy terra && pytest
  ```
- Each workstream ships its own tests and a docs page; nothing is "done" without both.

## 7. Commits

- Small, atomic, independently valid commits with clear messages. One logical change per
  commit; never batch unrelated changes.
- Message style: a concise imperative subject (optionally `WSn:`/`Phase n:` prefixed), then a
  body explaining *why* when it isn't obvious.
- Git is also the **audit trail** for memory content; keep history clean and meaningful.

## 8. Documentation

- Every public function/interface/complex decision is documented. Update the relevant
  `docs/` page (and the README if behavior changes) in the **same** change.
- Docs are beginner-readable: explain the *why*, show a short example, link to the
  authoritative model/spec rather than duplicating it.

## 9. Architecture decisions

Record significant or contested decisions as an ADR in [`adr/`](adr/) (see
[`adr/0001-record-architecture-decisions.md`](adr/0001-record-architecture-decisions.md)).
One decision per file, numbered sequentially, immutable once `Accepted` (supersede with a
new ADR rather than editing history).
