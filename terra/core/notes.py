"""Markdown note format: parse, serialize, hash, and structure (WS2).

This module owns the *markdown ⇄ Note* boundary. Markdown on disk is Terra's
**source of truth**; everything here is a pure, side-effect-free transform between
the on-disk text and the typed :class:`terra.core.models.Note`.

Invariants this module guarantees:

* **Roundtrip.** ``parse_note(serialize_note(note))`` reproduces an equivalent
  note: identical frontmatter fields and a byte-identical body (after newline
  normalisation to ``\\n``).
* **No writes.** Serialisation returns a *string*; this module never touches the
  filesystem or the relational/vector tiers. Every store mutation goes through the
  WS1 write path, which calls :func:`serialize_note` to obtain the bytes to write.
* **content_hash = sha256(body).** The hash covers *only* the markdown body, so a
  metadata-only change (a new tag, an ``updated`` bump) does not churn the vector
  index. The body is exactly what WS3 embeds, so this is the right signal for the
  WS1 consistency ledger and the WS3 re-index pipeline.

The ``Note`` model and the canonical :func:`compute_content_hash` are owned by Phase
0 (:mod:`terra.core.models`); this module builds on them rather than re-implementing
hashing, so there is a single source of truth for what a note's content hash is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import yaml

from terra.core.links import extract_links
from terra.core.models import Note, canonicalize_body, compute_content_hash

__all__ = [
    "NoteParseError",
    "split_frontmatter",
    "parse_note",
    "serialize_note",
    "compute_content_hash",
    "verify_content_hash",
    "Section",
    "iter_sections",
    "heading_breadcrumbs",
    "extract_links",
]


class NoteParseError(ValueError):
    """Raised when a markdown file cannot be parsed as a Terra note.

    Parsing never fails silently: a missing or malformed frontmatter block is a
    hard error so that corruption surfaces immediately rather than producing a
    half-formed note.
    """


_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_DELIMITER = "---"


def _normalise_newlines(text: str) -> str:
    """Collapse CRLF/CR line endings to ``\\n`` (LF is Terra's canonical form)."""

    return text.replace("\r\n", "\n").replace("\r", "\n")


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split note text into its YAML frontmatter mapping and its markdown body.

    The on-disk format is exactly::

        ---
        <yaml frontmatter>
        ---
        <body, verbatim>

    :param text: the full contents of a note file.
    :returns: a ``(frontmatter, body)`` tuple. ``frontmatter`` is always a mapping;
        ``body`` is the verbatim remainder (newlines normalised to ``\\n``).
    :raises NoteParseError: if the opening/closing ``---`` fence is missing or the
        frontmatter is not a YAML mapping.
    """

    normalised = _normalise_newlines(text)
    lines = normalised.split("\n")
    if not lines or lines[0].strip() != _DELIMITER:
        raise NoteParseError("note is missing its opening '---' frontmatter fence")

    for idx in range(1, len(lines)):
        if lines[idx].strip() == _DELIMITER:
            fm_text = "\n".join(lines[1:idx])
            body = "\n".join(lines[idx + 1 :])
            try:
                loaded = yaml.safe_load(fm_text) if fm_text.strip() else {}
            except yaml.YAMLError as exc:  # explicit: never swallow a parse failure
                raise NoteParseError(f"invalid YAML in frontmatter: {exc}") from exc
            if loaded is None:
                loaded = {}
            if not isinstance(loaded, dict):
                raise NoteParseError(
                    "frontmatter must be a YAML mapping, "
                    f"got {type(loaded).__name__}"
                )
            return loaded, body

    raise NoteParseError("note is missing its closing '---' frontmatter fence")


def parse_note(text: str) -> Note:
    """Parse a note file's contents into a :class:`~terra.core.models.Note`.

    Frontmatter keys are passed through to the model untouched (so the model owns
    field validation); the markdown body is attached as the ``body`` field.

    :param text: full contents of a ``.md`` note file.
    :raises NoteParseError: if the frontmatter cannot be parsed.
    """

    frontmatter, body = split_frontmatter(text)
    data = dict(frontmatter)
    data["body"] = body
    # ``Note`` is ``extra="forbid"``: an unexpected frontmatter key (e.g. a typo)
    # fails loudly here rather than being silently dropped. ``content_hash`` is taken
    # from the file as-is and NOT recomputed — so WS1 can detect a body that no longer
    # matches its recorded hash via ``note.hash_matches()``.
    return Note.model_validate(data)


def serialize_note(note: Note) -> str:
    """Serialise a :class:`~terra.core.models.Note` back to on-disk markdown.

    Returns a string only — **writing is the WS1 write path's responsibility**. The
    frontmatter mapping comes straight from :meth:`Note.frontmatter` (the model owns
    field order and JSON rendering); the body is written in canonical form (LF, single
    trailing newline — see :func:`terra.core.models.canonicalize_body`) so the on-disk
    file always matches the form the content hash is taken over and diffs stay tidy.
    Notes built via ``Note.create``/``with_body`` already hold a canonical body, so this
    is a no-op for them and keeps serialize→parse byte-stable.
    """

    yaml_text = yaml.safe_dump(
        note.frontmatter(),
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    return f"{_DELIMITER}\n{yaml_text}{_DELIMITER}\n{canonicalize_body(note.body)}"


# NOTE: ``compute_content_hash`` is imported from :mod:`terra.core.models` and
# re-exported here (see ``__all__``) so callers can hash a body straight from the
# note-format module. There is exactly one hash implementation (DRY); it returns the
# canonical ``sha256:<hex>`` form the consistency ledger stores.


def verify_content_hash(body: str, expected: str) -> bool:
    """Return whether ``body`` hashes to ``expected`` (the canonical ``sha256:<hex>``)."""

    return compute_content_hash(body) == expected.strip()


@dataclass(frozen=True)
class Section:
    """A structural section of a note delimited by an ATX (``#``) heading.

    ATX headings are load-bearing in Terra: they double as WS3 chunk boundaries and
    as provenance breadcrumbs. :attr:`breadcrumb` is the ordered chain of ancestor
    headings ending with this section's own title (e.g.
    ``("Background", "Timeline")``), suitable for "heading breadcrumb" provenance.
    """

    level: int
    title: str
    breadcrumb: tuple[str, ...]
    line: int
    body: str


def iter_sections(body: str) -> list[Section]:
    """Parse a note body into its ATX-heading section tree (in document order).

    Headings inside fenced code blocks (```` ``` ```` / ``~~~``) are ignored so a
    ``#`` comment in a code sample is never mistaken for a heading. Content before
    the first heading is not emitted as a section (it has no heading to anchor a
    breadcrumb); callers that need a preamble can read it directly.
    """

    lines = _normalise_newlines(body).split("\n")
    headings: list[tuple[int, int, str]] = []  # (line_index, level, title)
    in_fence = False
    fence_marker = ""
    for index, line in enumerate(lines):
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence, fence_marker = False, ""
            continue
        if in_fence:
            continue
        match = re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if match:
            headings.append((index, len(match.group(1)), match.group(2).strip()))

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, title) ancestors
    for pos, (line_index, level, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        breadcrumb = tuple(t for _, t in stack) + (title,)
        stack.append((level, title))
        next_line = headings[pos + 1][0] if pos + 1 < len(headings) else len(lines)
        section_body = "\n".join(lines[line_index + 1 : next_line]).strip("\n")
        sections.append(
            Section(
                level=level,
                title=title,
                breadcrumb=breadcrumb,
                line=line_index,
                body=section_body,
            )
        )
    return sections


def heading_breadcrumbs(body: str) -> list[tuple[str, ...]]:
    """Return the heading breadcrumb for every section, in document order."""

    return [section.breadcrumb for section in iter_sections(body)]
