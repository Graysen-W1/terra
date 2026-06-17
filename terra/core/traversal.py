"""Read-only traversal of cross-linked notes to reconstruct prior context (WS2).

Agents rebuild context by *walking notes*, not by replaying raw transcripts. This
module reads notes from disk (via :func:`terra.core.notes.parse_note`), builds the
in-memory :class:`~terra.core.links.LinkGraph`, and exposes breadth-first traversal
plus a "gather prior context" entry point over a chat's distilled ``memory`` folder.

Everything here is **read-only**: it never writes the markdown, relational, or
vector tiers (those go through the WS1 write path). It is the traversal half of WS2;
ranked semantic retrieval is WS3's job.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from terra.core import layout
from terra.core.links import LinkGraph
from terra.core.notes import parse_note

if TYPE_CHECKING:  # pragma: no cover - typing only
    from terra.core.models import Note

__all__ = [
    "Direction",
    "VisitedNote",
    "read_note_file",
    "read_chat_notes",
    "read_memory_notes",
    "build_chat_graph",
    "traverse",
    "gather_prior_context",
]

Direction = Literal["forward", "back", "both"]


@dataclass(frozen=True)
class VisitedNote:
    """A note reached during traversal, tagged with its breadth-first depth."""

    note_id: str
    depth: int


def read_note_file(path: Path | str) -> Note:
    """Read and parse a single note file (read-only).

    :raises FileNotFoundError: if ``path`` does not exist.
    :raises terra.core.notes.NoteParseError: if the file is not a valid note.
    """

    text = Path(path).read_text(encoding="utf-8")
    return parse_note(text)


def _read_notes_in(directory: Path) -> list[Note]:
    """Parse every top-level ``.md`` file in ``directory`` (non-recursive)."""

    if not directory.is_dir():
        return []
    notes: list[Note] = []
    for path in sorted(directory.glob(f"*{layout.NOTE_SUFFIX}")):
        if path.is_file():
            notes.append(read_note_file(path))
    return notes


def read_chat_notes(root: Path | str, loc: layout.ChatLocation) -> list[Note]:
    """Read all atomic notes directly under a chat folder (excludes ``memory/``)."""

    loc.validate()
    return _read_notes_in(layout.chat_dir(root, loc.case, loc.project, loc.chat))


def read_memory_notes(root: Path | str, loc: layout.ChatLocation) -> list[Note]:
    """Read the distilled saved-memory notes under a chat's ``memory`` folder."""

    loc.validate()
    return _read_notes_in(layout.memory_dir(root, loc))


def build_chat_graph(root: Path | str, loc: layout.ChatLocation) -> LinkGraph:
    """Build the link graph over a chat's notes (chat notes + memory notes)."""

    notes = read_chat_notes(root, loc) + read_memory_notes(root, loc)
    return LinkGraph.from_notes(notes)


def traverse(
    graph: LinkGraph,
    start: str,
    *,
    max_depth: int = 2,
    direction: Direction = "both",
) -> list[VisitedNote]:
    """Breadth-first walk of the link graph from ``start`` up to ``max_depth``.

    :param direction: which edges to follow — ``"forward"`` (links out),
        ``"back"`` (backlinks), or ``"both"``.
    :returns: visited notes in BFS order, each with the depth at which it was first
        reached. ``start`` itself is included at depth 0.
    :raises ValueError: if ``max_depth`` is negative or ``direction`` is unknown.
    """

    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    if direction not in ("forward", "back", "both"):
        raise ValueError(f"unknown direction: {direction!r}")

    visited: dict[str, int] = {start: 0}
    order: list[VisitedNote] = [VisitedNote(start, 0)]
    queue: deque[str] = deque([start])
    while queue:
        current = queue.popleft()
        depth = visited[current]
        if depth >= max_depth:
            continue
        if direction == "forward":
            nexts = graph.forward_links(current)
        elif direction == "back":
            nexts = graph.backlinks(current)
        else:
            nexts = sorted(graph.neighbors(current))
        for neighbor in nexts:
            if neighbor not in visited:
                visited[neighbor] = depth + 1
                order.append(VisitedNote(neighbor, depth + 1))
                queue.append(neighbor)
    return order


def gather_prior_context(
    root: Path | str,
    loc: layout.ChatLocation,
    *,
    max_notes: int | None = None,
    newest_first: bool = True,
) -> list[Note]:
    """Return a chat's distilled memory notes ordered by recency.

    This is the primary "what did we establish before?" entry point: it reads the
    per-chat ``memory`` folder (the distilled saved memories, not raw transcripts)
    and orders them by ``updated`` so an agent can rehydrate the most recent context
    first.

    :param max_notes: optional cap on how many notes to return (after ordering).
    :param newest_first: order most-recently-updated first when ``True``.
    """

    if max_notes is not None and max_notes < 0:
        raise ValueError("max_notes must be non-negative")
    notes = read_memory_notes(root, loc)
    # ``updated`` is a required, tz-aware field on every Note, so it is a total order.
    notes.sort(key=lambda note: note.updated, reverse=newest_first)
    if max_notes is not None:
        notes = notes[:max_notes]
    return notes
