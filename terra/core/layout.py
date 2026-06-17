"""Filesystem layout for the ``cases → projects → chats`` hierarchy (WS2).

Terra organises memory on disk as::

    <root>/cases/<case>/projects/<project>/chats/<chat>/
        <note-id>.md              # atomic chat notes
        memory/<note-id>.md       # distilled, saved memories for this chat

This module is the single source of truth for that path scheme. It is pure path
arithmetic over :class:`pathlib.Path` — **it performs no I/O writes**; listing
helpers only read directory entries. All callers that build a path from
user/agent-supplied names must go through :func:`validate_slug` (enforced by every
helper here) so that a hostile ``case``/``project``/``chat``/``note_id`` can never
escape ``root`` via ``..`` or an absolute path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

__all__ = [
    "CASES_DIR",
    "PROJECTS_DIR",
    "CHATS_DIR",
    "MEMORY_DIR",
    "NOTE_SUFFIX",
    "InvalidSlugError",
    "validate_slug",
    "slugify",
    "ChatLocation",
    "cases_root",
    "case_dir",
    "project_dir",
    "chat_dir",
    "memory_dir",
    "note_path",
    "memory_note_path",
    "parse_note_path",
    "chat_location_of",
    "path_for_note_location",
    "ChatLocationLike",
    "NoteLocationLike",
    "ParsedNotePath",
    "list_cases",
    "list_projects",
    "list_chats",
]

CASES_DIR = "cases"
PROJECTS_DIR = "projects"
CHATS_DIR = "chats"
MEMORY_DIR = "memory"
NOTE_SUFFIX = ".md"

# A slug is one path segment: it must start alphanumeric and may then contain
# alphanumerics, dash, underscore, or dot. This deliberately excludes path
# separators, ``..``, leading dots, whitespace, and control characters.
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MAX_SLUG_LEN = 128
_RESERVED = {".", ".."}


class InvalidSlugError(ValueError):
    """Raised when a path segment is unsafe or malformed.

    Rejecting bad slugs up front is the primary defence against path-traversal: a
    name containing ``/``, ``..``, a leading dot, or a null byte never reaches the
    filesystem.
    """


def validate_slug(name: str, *, kind: str = "name") -> str:
    """Validate and return a single safe path segment.

    :param name: the candidate slug (case/project/chat id or note id stem).
    :param kind: a label used in error messages (e.g. ``"case"``).
    :raises InvalidSlugError: if ``name`` is empty, too long, reserved (``.``/``..``)
        or contains anything outside ``[A-Za-z0-9._-]`` / not starting alphanumeric.
    """

    if not isinstance(name, str) or not name:
        raise InvalidSlugError(f"{kind} must be a non-empty string")
    if name in _RESERVED:
        raise InvalidSlugError(f"{kind} {name!r} is reserved")
    if len(name) > _MAX_SLUG_LEN:
        raise InvalidSlugError(f"{kind} {name!r} exceeds {_MAX_SLUG_LEN} characters")
    if "\x00" in name:
        raise InvalidSlugError(f"{kind} contains a null byte")
    if not _SLUG_RE.match(name):
        raise InvalidSlugError(
            f"{kind} {name!r} is not a valid slug "
            "(allowed: alphanumerics, '.', '-', '_'; must start alphanumeric)"
        )
    return name


def slugify(text: str) -> str:
    """Derive a safe slug from arbitrary text (lowercase, dash-separated).

    Useful for turning a human title into a directory name. The result always
    satisfies :func:`validate_slug`.

    :raises InvalidSlugError: if ``text`` contains no slug-able characters.
    """

    lowered = text.strip().lower()
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", lowered).strip("-._")
    if not cleaned or cleaned in _RESERVED:
        raise InvalidSlugError(f"cannot derive a slug from {text!r}")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return validate_slug(cleaned[:_MAX_SLUG_LEN], kind="slug")


@dataclass(frozen=True)
class ChatLocation:
    """The ``(case, project, chat)`` coordinates that locate a single chat folder."""

    case: str
    project: str
    chat: str

    def validate(self) -> ChatLocation:
        """Validate all three segments; returns ``self`` for chaining."""

        validate_slug(self.case, kind="case")
        validate_slug(self.project, kind="project")
        validate_slug(self.chat, kind="chat")
        return self


def cases_root(root: Path | str) -> Path:
    """Return ``<root>/cases``."""

    return Path(root) / CASES_DIR


def case_dir(root: Path | str, case: str) -> Path:
    """Return ``<root>/cases/<case>``."""

    return cases_root(root) / validate_slug(case, kind="case")


def project_dir(root: Path | str, case: str, project: str) -> Path:
    """Return ``<root>/cases/<case>/projects/<project>``."""

    return (
        case_dir(root, case)
        / PROJECTS_DIR
        / validate_slug(project, kind="project")
    )


def chat_dir(root: Path | str, case: str, project: str, chat: str) -> Path:
    """Return the chat folder ``.../chats/<chat>``."""

    return (
        project_dir(root, case, project)
        / CHATS_DIR
        / validate_slug(chat, kind="chat")
    )


def _chat_dir_from(root: Path | str, loc: ChatLocation) -> Path:
    return chat_dir(root, loc.case, loc.project, loc.chat)


def memory_dir(root: Path | str, loc: ChatLocation) -> Path:
    """Return the per-chat distilled-memory folder ``.../<chat>/memory``."""

    return _chat_dir_from(root, loc) / MEMORY_DIR


def note_path(root: Path | str, loc: ChatLocation, note_id: str) -> Path:
    """Return the path of a chat note ``.../<chat>/<note_id>.md``."""

    return _chat_dir_from(root, loc) / f"{validate_slug(note_id, kind='note id')}{NOTE_SUFFIX}"


def memory_note_path(root: Path | str, loc: ChatLocation, note_id: str) -> Path:
    """Return the path of a distilled memory note ``.../memory/<note_id>.md``."""

    return memory_dir(root, loc) / f"{validate_slug(note_id, kind='note id')}{NOTE_SUFFIX}"


@dataclass(frozen=True)
class ParsedNotePath:
    """The structured coordinates recovered from a note's path (for provenance)."""

    location: ChatLocation
    note_id: str
    is_memory: bool


def parse_note_path(root: Path | str, path: Path | str) -> ParsedNotePath:
    """Recover ``(case, project, chat, note_id, is_memory)`` from a note path.

    The inverse of :func:`note_path` / :func:`memory_note_path`, used to attach
    provenance (file path → coordinates) to a retrieved note.

    :raises InvalidSlugError: if ``path`` is not within ``root`` or does not match
        the expected ``cases/.../projects/.../chats/...`` shape.
    """

    root_resolved = Path(root).resolve()
    target = Path(path).resolve()
    try:
        rel = target.relative_to(root_resolved)
    except ValueError as exc:
        raise InvalidSlugError(f"{path!r} is not inside root {root!r}") from exc

    parts = rel.parts
    if parts[-1].endswith(NOTE_SUFFIX) is False:
        raise InvalidSlugError(f"{path!r} is not a {NOTE_SUFFIX} note")
    note_id = parts[-1][: -len(NOTE_SUFFIX)]

    # Disambiguate chat vs memory note by DEPTH, not by name, so a chat literally named
    # "memory" still round-trips (chat note = 7 segments, memory note = 8 with a trailing
    # "memory" dir). Matching on ``parts[-2] == "memory"`` alone would misread such a chat.
    #   chat note:   cases/<case>/projects/<project>/chats/<chat>/<id>.md          (7)
    #   memory note: cases/<case>/projects/<project>/chats/<chat>/memory/<id>.md   (8)
    expected = (CASES_DIR, None, PROJECTS_DIR, None, CHATS_DIR, None)
    if len(parts) == len(expected) + 1:
        is_memory = False
        head = parts[:-1]
    elif len(parts) == len(expected) + 2 and parts[-2] == MEMORY_DIR:
        is_memory = True
        head = parts[:-2]
    else:
        raise InvalidSlugError(f"{path!r} does not match the chat layout")
    for got, want in zip(head, expected, strict=True):
        if want is not None and got != want:
            raise InvalidSlugError(f"{path!r} does not match the chat layout")

    location = ChatLocation(case=head[1], project=head[3], chat=head[5]).validate()
    return ParsedNotePath(
        location=location,
        note_id=validate_slug(note_id, kind="note id"),
        is_memory=is_memory,
    )


class ChatLocationLike(Protocol):
    """Structural type for anything carrying ``(case, project, chat)`` coordinates.

    :class:`terra.core.models.NoteLocation` satisfies this, which lets ``layout``
    interoperate with the model without importing it (no inward→model dependency).
    """

    case: str
    project: str
    chat: str


class NoteLocationLike(ChatLocationLike, Protocol):
    """A :class:`ChatLocationLike` that also identifies a specific note file."""

    note_id: str
    filename: str | None
    is_memory: bool


def chat_location_of(loc: ChatLocationLike) -> ChatLocation:
    """Adapt a :class:`terra.core.models.NoteLocation` to a ``ChatLocation``.

    Accepts anything exposing ``case``/``project``/``chat`` (see
    :class:`ChatLocationLike`), so ``layout`` stays decoupled from the model.
    """

    return ChatLocation(case=loc.case, project=loc.project, chat=loc.chat).validate()


def path_for_note_location(root: Path | str, loc: NoteLocationLike) -> Path:
    """Return the absolute, slug-validated path for a ``NoteLocation``.

    A memory note (``loc.is_memory``) resolves under the chat's ``memory/`` subfolder;
    an ordinary note sits directly in the chat directory — matching ``NoteLocation.relpath``.
    Honours an explicit ``filename`` if present (validating its stem), otherwise uses
    ``<note_id>.md``. This is the validated counterpart to ``NoteLocation.relpath`` and
    the bridge WS1/WS5 use to resolve a ledger location to a real file path.
    """

    chat = _chat_dir_from(root, chat_location_of(loc))
    base = chat / MEMORY_DIR if getattr(loc, "is_memory", False) else chat
    filename = loc.filename
    if filename:
        if "/" in filename or "\\" in filename or not filename.endswith(NOTE_SUFFIX):
            raise InvalidSlugError(f"unsafe note filename: {filename!r}")
        validate_slug(filename[: -len(NOTE_SUFFIX)], kind="note id")
        return base / filename
    return base / f"{validate_slug(loc.note_id, kind='note id')}{NOTE_SUFFIX}"


def _list_subdirs(parent: Path) -> list[str]:
    """Return sorted names of immediate subdirectories of ``parent`` (empty if none)."""

    if not parent.is_dir():
        return []
    return sorted(child.name for child in parent.iterdir() if child.is_dir())


def list_cases(root: Path | str) -> list[str]:
    """List existing case slugs under ``<root>/cases`` (read-only)."""

    return _list_subdirs(cases_root(root))


def list_projects(root: Path | str, case: str) -> list[str]:
    """List existing project slugs under a case (read-only)."""

    return _list_subdirs(case_dir(root, case) / PROJECTS_DIR)


def list_chats(root: Path | str, case: str, project: str) -> list[str]:
    """List existing chat slugs under a project (read-only)."""

    return _list_subdirs(project_dir(root, case, project) / CHATS_DIR)
