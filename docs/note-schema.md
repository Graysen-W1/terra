# Note Schema

> The on-disk format of a Terra memory. This is a **shared contract**: the pydantic model in
> `terra/core/models.py` (`Note`) is authoritative, and this document explains it. No
> workstream changes the schema without updating both this doc and the model, and flagging
> the others (see [`conventions.md`](conventions.md)).

## 1. A note is one markdown file

Every memory is a single file: a YAML **frontmatter** block followed by a markdown **body**.

```markdown
---
id: 019ed68e-cf3c-753b-89e9-9ae333df5788
type: decision
created: 2026-06-17T16:40:00+00:00
updated: 2026-06-17T16:40:00+00:00
title: Use sqlite-vec for the embedded vector index
tags: [architecture, storage]
links:
  - 019ed690-1a2b-7c00-8000-000000000001
source_refs:
  - path: assets/benchmark.pdf
    kind: file
    content_hash: sha256:9f86d0818...
    locator: p.3
content_hash: sha256:4e8772f00d5e1c...
---

We will use **sqlite-vec** for the desktop/embedded `VectorIndex`. It co-locates with the
SQLite ops store in a single file. See [[019ed690-1a2b-7c00-8000-000000000001]] for the
benchmark that informed this.
```

The body is everything after the closing `---`. **`content_hash` covers the body only** —
never the frontmatter (the frontmatter holds derived fields like `updated` and
`content_hash` itself, which would make the hash self-referential).

## 2. Fields

| Field | Type | Required | Meaning |
|-------|------|----------|---------|
| `id` | string (UUIDv7) | yes | Stable identity for the life of the note. UUIDv7 is **time-orderable**, so ids sort by creation. Generate with `models.new_note_id()`. |
| `type` | `NoteType` | yes | One of: `note, memory, fact, entity, decision, summary, document, reference`. |
| `created` | datetime (ISO-8601, UTC) | yes | Set once at creation. Must be timezone-aware. |
| `updated` | datetime (ISO-8601, UTC) | yes | Bumped on every body change. |
| `tags` | list[string] | no (default `[]`) | Free-form tags; part of the metadata pre-filter. |
| `links` | list[string] | no (default `[]`) | Outbound links to other note **ids** (rendered `[[note-id]]` in the body). |
| `source_refs` | list[`SourceRef`] | no (default `[]`) | Provenance pointers (see §3). |
| `content_hash` | string (`sha256:<hex>`) | yes | `sha256` of the **body**. The consistency-ledger key. Compute with `models.compute_content_hash(body)`. |
| `title` | string | no | Optional human-facing title (for UI/breadcrumbs). |
| `body` | markdown | yes | The note content. NOT serialized into frontmatter — it *is* the markdown after the frontmatter. |

### `SourceRef` (structured — not a bare string)

| Field | Type | Meaning |
|-------|------|---------|
| `path` | string | Relative path, URL, or note-id of the source. |
| `kind` | `SourceKind` | `file` \| `url` \| `note` \| `chat`. |
| `content_hash` | string \| null | Hash of the referenced source bytes, if hashable (pins the exact bytes parsed). |
| `locator` | string \| null | Sub-location: page range, heading, line span. |

## 3. Cross-links

Notes reference each other by **id**, written `[[note-id]]` in the body, and mirrored in the
`links` frontmatter list. Links are **bidirectional**: the backlink index is maintained by
WS2's link layer (it is *derived* — rebuildable by scanning bodies). Linking by id (not by
title/path) keeps links stable when a note is renamed or retitled.

## 4. Canonicalization (so the hash is deterministic)

Two writers serializing "the same" note must produce the same `content_hash`. The body is
canonicalized before hashing:

- UTF-8 encoding.
- LF line endings (`\n`), never CRLF.
- Exactly one trailing newline.

`compute_content_hash` hashes the canonical body bytes. Reconciliation re-reads the file,
extracts and canonicalizes the body, and re-hashes to detect drift (see
[`consistency-spec.md`](consistency-spec.md)).

## 5. Construction (use the helpers — don't hand-build)

```python
from terra.core.models import Note, NoteType, SourceRef

note = Note.create(
    body="# Hearing notes\n\nJudge granted the motion.",
    type=NoteType.memory,
    tags=["matter-123", "hearing"],
    source_refs=[SourceRef(path="assets/transcript.pdf", content_hash="sha256:...")],
)
# note.id, note.content_hash, note.created/updated are filled in correctly.

edited = note.with_body(note.body + "\n\nFollow-up scheduled.")
# edited.content_hash is recomputed; edited.updated is bumped.

frontmatter_dict = note.frontmatter()   # everything except body, ready for YAML
assert note.hash_matches()              # integrity check
```

**Always** use `Note.create` / `Note.with_body`; they keep `content_hash` and `updated` in
lockstep with the body. Writing those fields by hand is how drift starts.

## 6. Atomicity rule

Notes are **atomic and short** — one idea per note, cross-linked to related notes. This is
what makes structure-aware chunking, precise retrieval, and clean diffs work. A long
document is ingested as a `document` note (extracted text) plus a `SourceRef` to the
preserved binary, not pasted wholesale into one giant note.

## 7. Location

A note's place in the tree is `cases/<case>/projects/<project>/chats/<chat>/<id>.md`,
modeled by `NoteLocation` (`case, project, chat, note_id, filename?`; `.relpath` gives the
path). The `(case, project, chat)` triple is both the retrieval scope and the tenancy
boundary. Slug rules for the path segments are owned by WS2's layout module.
