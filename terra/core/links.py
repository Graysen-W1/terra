"""Wiki-style ``[[note-id]]`` links and the in-memory link graph (WS2).

Terra notes cross-reference each other Zettelkasten-style with ``[[note-id]]``
links. Per the schema decision, **forward edges live in the note frontmatter**
(``Note.links``) and are authoritative on disk; the relational tier additionally
stores forward + back edges so that *backlinks are a query, not a file scan* at
scale.

This module provides the pure, in-memory counterpart used to (a) derive forward
edges from a body when validating/reconciling frontmatter, and (b) compute
backlinks/neighbours/broken-links for traversal and for populating the relational
backlink index. It has no dependency on the ``Note`` model or the filesystem, so it
is independently testable.

A link target may be written as ``[[id]]``, ``[[id|alias]]`` (display alias), or
``[[id#heading]]`` (deep link to a section); only the bare note id is extracted.
Links inside fenced or inline code are ignored.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Protocol, runtime_checkable

__all__ = [
    "WIKILINK_RE",
    "extract_links",
    "LinkGraph",
    "HasLinks",
]

# ``[[ target (#heading)? (| alias)? ]]`` — capture only the target note id.
WIKILINK_RE = re.compile(r"\[\[\s*([^\[\]|#]+?)\s*(?:#[^\[\]|]*)?(?:\|[^\[\]]*)?\]\]")

_FENCED_CODE_RE = re.compile(r"(?ms)^[ \t]*(`{3,}|~{3,}).*?^[ \t]*\1[ \t]*$")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")


@runtime_checkable
class HasLinks(Protocol):
    """Structural type for anything carrying a note id and forward links.

    :class:`terra.core.models.Note` satisfies this, but so does any lightweight
    stand-in, which keeps this module decoupled from the model.
    """

    id: str
    links: list[str]


def _strip_code(text: str) -> str:
    """Remove fenced and inline code spans so links inside code are not matched."""

    without_fences = _FENCED_CODE_RE.sub("", text)
    return _INLINE_CODE_RE.sub("", without_fences)


def extract_links(text: str) -> list[str]:
    """Extract ``[[note-id]]`` link targets from markdown, de-duplicated in order.

    Aliases (``|...``) and section anchors (``#...``) are stripped to the bare id.
    Returns the distinct targets in first-appearance order (stable and
    deterministic), ignoring any links that appear inside code spans.
    """

    seen: dict[str, None] = {}
    for match in WIKILINK_RE.finditer(_strip_code(text)):
        target = match.group(1).strip()
        if target:
            seen.setdefault(target, None)
    return list(seen)


class LinkGraph:
    """A directed graph of note links with O(1) forward and backward lookup.

    Built from authoritative frontmatter forward edges (:meth:`from_notes`) or from
    a raw mapping (:meth:`from_edges`). Backlinks are the reverse adjacency — the
    same relationship the relational tier indexes for scalable backlink queries.
    """

    def __init__(self) -> None:
        self._forward: dict[str, list[str]] = {}
        self._back: dict[str, set[str]] = {}
        self._nodes: set[str] = set()

    # -- construction ---------------------------------------------------------

    @classmethod
    def from_edges(cls, edges: Mapping[str, Iterable[str]]) -> LinkGraph:
        """Build a graph from a ``{source_id: [target_id, ...]}`` mapping."""

        graph = cls()
        for source, targets in edges.items():
            graph.add_node(source, targets)
        return graph

    @classmethod
    def from_notes(cls, notes: Iterable[HasLinks]) -> LinkGraph:
        """Build a graph from notes, using each note's frontmatter ``links``."""

        graph = cls()
        for note in notes:
            graph.add_node(note.id, note.links)
        return graph

    def add_node(self, note_id: str, links: Iterable[str] = ()) -> None:
        """Register ``note_id`` and its forward links (idempotent per id)."""

        self._nodes.add(note_id)
        forward = self._forward.setdefault(note_id, [])
        for target in links:
            if target not in forward:
                forward.append(target)
            self._back.setdefault(target, set()).add(note_id)

    # -- queries --------------------------------------------------------------

    def nodes(self) -> list[str]:
        """Return all known note ids (sources and link targets), sorted."""

        return sorted(self._nodes | set(self._back))

    def forward_links(self, note_id: str) -> list[str]:
        """Return the ids ``note_id`` links *to*, in declaration order."""

        return list(self._forward.get(note_id, ()))

    def backlinks(self, note_id: str) -> list[str]:
        """Return the ids that link *to* ``note_id`` (sorted, deterministic)."""

        return sorted(self._back.get(note_id, ()))

    def neighbors(self, note_id: str) -> set[str]:
        """Return the union of forward links and backlinks for ``note_id``."""

        return set(self.forward_links(note_id)) | set(self.backlinks(note_id))

    def broken_links(self) -> list[tuple[str, str]]:
        """Return ``(source, target)`` pairs whose target is not a known node.

        A broken link is a forward edge pointing at an id that no note in the graph
        defines — useful for reconciliation reporting (WS1).
        """

        defined = self._nodes
        broken: list[tuple[str, str]] = []
        for source, targets in self._forward.items():
            for target in targets:
                if target not in defined:
                    broken.append((source, target))
        return sorted(broken)
