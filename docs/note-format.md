# Terra Note Format & Traversal (WS2)

This document specifies the **markdown memory format** Terra agents read and write, and
the **traversal API** used to reconstruct prior context. It is the contract for the WS2
modules:

| Module | Responsibility |
| --- | --- |
| `terra/core/notes.py` | Parse/serialize a note's frontmatter + body; structure-aware section/heading parsing; content hashing. |
| `terra/core/links.py` | Extract `[[note-id]]` links; build the in-memory forward/back link graph. |
| `terra/core/layout.py` | The `cases → projects → chats` path scheme, the per-chat `memory/` folder, and slug validation. |
| `terra/core/traversal.py` | Read-only walking of notes to gather prior context. |

> **Markdown is the source of truth.** Everything here transforms *between* on-disk
> markdown and the typed [`Note`](../terra/core/models.py) model. None of these modules
> writes to disk or to the relational/vector tiers — **all writes go through the WS1 write
> path**, which calls `serialize_note()` to get the bytes to persist. WS2 only *reads* and
> *transforms*.

---

## 1. On-disk note file

A note is a single UTF-8 markdown file named `<note-id>.md`. It is YAML frontmatter
between `---` fences, followed by the markdown body, verbatim:

```markdown
---
id: 0192f0c4-7e3a-7b6c-9c2a-2b1d5e6f7a80
type: decision
created: '2026-06-17T15:04:05Z'
updated: '2026-06-17T15:04:05Z'
tags:
- retrieval
- adr
links:
- 0192f0c4-7e3a-7b6c-9c2a-aaaaaaaaaaaa
source_refs:
- path: assets/contract.pdf
  kind: file
  content_hash: sha256:…
  locator: p.3
content_hash: sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08
title: Use RRF for fusion
---
# Use RRF for fusion

Body text with a cross-link to [[0192f0c4-7e3a-7b6c-9c2a-aaaaaaaaaaaa]].
```

### Frontmatter fields

The frontmatter is exactly the [`Note`](../terra/core/models.py) model minus `body`
(see `Note.frontmatter()`). The model is **strict** (`extra="forbid"`): an unknown or
misspelled key makes `parse_note()` fail loudly rather than silently dropping data.

| Field | Type | Notes |
| --- | --- | --- |
| `id` | str | UUIDv7 — time-orderable, stable for the life of the note. |
| `type` | enum | `note`, `memory`, `fact`, `entity`, `decision`, `summary`, `document`, `reference`. |
| `created` / `updated` | datetime | ISO-8601, **UTC and tz-aware** (naive values are rejected). |
| `tags` | list[str] | Free-form tags; also a relational pre-filter dimension. |
| `links` | list[str] | **Forward** edges only — the note-ids this note points at (see §3). |
| `source_refs` | list[SourceRef] | Provenance pointers (`path`, `kind`, `content_hash`, `locator`). |
| `content_hash` | str | `sha256:<hex>` of the **body only** (see §2). |
| `title` | str \| None | Optional human-facing title. |

### Body conventions

- **Bodies are canonical.** `Note.create()` / `note.with_body()` store the body in
  canonical form (`terra.core.models.canonicalize_body`): **LF line endings and exactly
  one trailing newline** (an empty body stays empty). `parse_note()` also normalises
  CRLF/CR to `\n` on read.
- `serialize_note()` writes the body in **canonical** form after the closing `---`, so
  the on-disk file always matches the form the content hash is taken over; serialize→parse
  roundtrips a canonical body byte-for-byte.
- ATX headings (`#`–`######`) are **load-bearing** (see §4): they double as WS3 chunk
  boundaries and as provenance breadcrumbs.

### API

```python
from terra.core.notes import parse_note, serialize_note, split_frontmatter

note = parse_note(path.read_text())          # -> Note  (raises NoteParseError on malformed)
text = serialize_note(note)                   # -> str   (WS1 writes this)
frontmatter, body = split_frontmatter(text)   # -> (dict, str)
```

`parse_note()` **does not** recompute `content_hash`; it preserves the stored value so
WS1/reconciliation can detect a body that no longer matches its hash via
`note.hash_matches()`.

---

## 2. Content hashing

`content_hash = sha256(canonicalize_body(body))` in the canonical `sha256:<hex>` form.
The body is canonicalized (LF, exactly one trailing newline) **before** hashing, so the
same logical content yields the same hash across writers and round-trips — this is what
prevents false-`STALE` drift when WS1 reconciles a freshly-written note. The single
implementation lives in `terra.core.models.compute_content_hash` and is **re-exported**
from `terra.core.notes` (DRY — there is exactly one definition of a note's content hash).

The hash covers the **body only**, never the frontmatter. Rationale:

- The body is what WS3 embeds, so a body-only hash is the precise "does the index need
  rebuilding?" signal the **WS1 consistency ledger** compares against.
- Metadata-only edits (a new tag, an `updated` bump) do **not** churn the vector index.
- Hashing the frontmatter would be self-referential (`content_hash`/`updated` live there).

```python
from terra.core.notes import compute_content_hash, verify_content_hash

h = compute_content_hash("body text")        # 'sha256:…'
verify_content_hash("body text", note.content_hash)  # -> bool
```

---

## 3. Links & the link graph

Notes cross-reference each other Zettelkasten-style with `[[note-id]]`. Supported forms,
all reduced to the bare note-id:

- `[[note-id]]`
- `[[note-id|display alias]]`
- `[[note-id#heading]]` (deep link to a section)

Links inside fenced or inline code are ignored.

**Edge-storage rule (decided):** the note frontmatter stores **forward edges only**
(`Note.links`). The relational tier additionally stores forward **and** back edges, so
**backlinks are a relational query, not a file scan** at scale. `links.py` is the pure,
in-memory counterpart used to (a) derive forward edges from a body when validating or
reconciling frontmatter and (b) compute backlinks/neighbours/broken-links for traversal
and for populating that relational backlink index.

```python
from terra.core.links import extract_links, LinkGraph

extract_links(body)                  # -> ['note-a', 'note-b']  (deduped, in order)

g = LinkGraph.from_notes(notes)      # uses each note's frontmatter `links`
g.forward_links("a")                 # ids a -> ?
g.backlinks("c")                     # ids ? -> c   (reverse adjacency)
g.neighbors("b")                     # forward ∪ back
g.broken_links()                     # [(src, target)] where target is undefined
```

> **Consistency invariant:** a note's frontmatter `links` should equal
> `extract_links(note.body)`. The WS1 write path / reconciliation job is responsible for
> keeping them in sync; `extract_links` is provided here for that purpose.

---

## 4. Headings as structure (breadcrumbs + chunk boundaries)

ATX headings define a section tree. `iter_sections()` returns each section with its
heading **breadcrumb** — the ordered chain of ancestor headings ending with the section's
own title — which becomes the `heading_breadcrumb` provenance WS3 attaches to chunks.

```python
from terra.core.notes import iter_sections, heading_breadcrumbs

# body: "# Case\n…\n## Hearing\n…\n### Ruling\n…"
heading_breadcrumbs(body)
# -> [('Case',), ('Case', 'Hearing'), ('Case', 'Hearing', 'Ruling')]
```

Headings inside code fences are not treated as headings; content before the first heading
is not emitted as a section.

---

## 5. Folder layout

```
<root>/cases/<case>/projects/<project>/chats/<chat>/
    <note-id>.md            # atomic chat notes
    memory/<note-id>.md     # distilled, saved memories for this chat
    assets/…                # preserved binaries (WS4), referenced by source_refs
```

`layout.py` is the **single source of truth** for this scheme and is pure path arithmetic
(no writes; listing helpers only read directory entries).

### Slug validation (security)

Every path segment supplied by an agent/user (`case`, `project`, `chat`, `note_id`) is
passed through `validate_slug()` by **every** path helper. A slug must start alphanumeric
and contain only `[A-Za-z0-9._-]` (≤128 chars); `..`, `.`, leading dots, path separators,
whitespace, and null bytes are rejected. This is the primary defence against
**path-traversal** — a hostile name can never escape `root`.

```python
from terra.core import layout

loc = layout.ChatLocation("acme", "merger", "kickoff")
layout.note_path(root, loc, note_id)          # .../chats/kickoff/<id>.md
layout.memory_note_path(root, loc, note_id)   # .../chats/kickoff/memory/<id>.md
layout.parse_note_path(root, path)            # -> ParsedNotePath(location, note_id, is_memory)
layout.slugify("Project: Phoenix!")           # -> 'project-phoenix'
layout.list_cases(root)                       # read-only directory listing
```

For interop with `terra.core.models.NoteLocation`, `path_for_note_location()` returns the
validated absolute path (the validated counterpart to `NoteLocation.relpath`), honouring
`NoteLocation.is_memory` (memory notes resolve under the chat's `memory/` subfolder). The
`ChatLocationLike` / `NoteLocationLike` protocols keep `layout` decoupled from the model.

---

## 6. Traversal — reconstructing prior context

Agents rebuild context by **walking notes, not replaying transcripts**. `traversal.py` is
strictly read-only.

```python
from terra.core import traversal

traversal.read_chat_notes(root, loc)          # atomic notes in the chat (excludes memory/)
traversal.read_memory_notes(root, loc)        # distilled memories under memory/
graph = traversal.build_chat_graph(root, loc) # LinkGraph over chat + memory notes

# Breadth-first walk from a starting note:
traversal.traverse(graph, start_id, max_depth=2, direction="both")
# -> [VisitedNote(note_id, depth), …]   direction: "forward" | "back" | "both"

# Primary "what did we establish before?" entry point:
traversal.gather_prior_context(root, loc, max_notes=10, newest_first=True)
# -> distilled memory notes ordered by `updated`
```

`gather_prior_context()` reads the per-chat `memory/` folder — the distilled saved
memories — ordered by recency, so an agent can rehydrate the most recent context first.
Ranked *semantic* retrieval (dense + BM25 + RRF) is **WS3's** job; WS2 provides the
structural read + link-walk that retrieval and provenance build on.

---

## 7. Boundaries with other workstreams

- **WS1 (write path/consistency):** owns all writes. Calls `serialize_note()`; relies on
  `content_hash`/`hash_matches()` for the ledger; uses `extract_links()` to keep
  frontmatter `links` and the relational backlink index in sync.
- **WS3 (index/retrieval):** consumes `iter_sections()` heading breadcrumbs for
  structure-aware chunking and provenance.
- **WS5 (storage backends):** uses `path_for_note_location()` / `ChatLocationLike` to map
  a ledger `NoteLocation` to a real path.

Any change to this format or these signatures is a shared-interface change: update this
doc and flag the affected workstreams via the Coordinator.
