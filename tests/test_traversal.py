"""Tests for the folder layout and note traversal (WS2: layout.py + traversal.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from terra.core import layout, traversal
from terra.core.layout import ChatLocation, InvalidSlugError
from terra.core.links import LinkGraph
from terra.core.models import Note, NoteLocation, NoteType, utcnow
from terra.core.notes import serialize_note

# ---------------------------------------------------------------------------
# Slug validation (path-traversal defence)
# ---------------------------------------------------------------------------


def test_validate_slug_accepts_safe_names():
    assert layout.validate_slug("Case-01_v2.draft") == "Case-01_v2.draft"


@pytest.mark.parametrize(
    "bad",
    ["", "..", ".", ".hidden", "a/b", "a\\b", "a b", "a\x00b", "-leading", "/abs"],
)
def test_validate_slug_rejects_unsafe(bad):
    with pytest.raises(InvalidSlugError):
        layout.validate_slug(bad)


def test_validate_slug_rejects_overlong():
    with pytest.raises(InvalidSlugError):
        layout.validate_slug("a" * 200)


def test_slugify_produces_valid_slug():
    assert layout.slugify("My Great Case!!  v2") == "my-great-case-v2"
    assert layout.validate_slug(layout.slugify("Hello, World"))


def test_slugify_rejects_empty_result():
    with pytest.raises(InvalidSlugError):
        layout.slugify("!!!")


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def test_path_helpers_build_expected_tree():
    loc = ChatLocation("c1", "p1", "ch1")
    np = layout.note_path("/root", loc, "note1")
    assert np == Path("/root/cases/c1/projects/p1/chats/ch1/note1.md")
    mp = layout.memory_note_path("/root", loc, "mem1")
    assert mp == Path("/root/cases/c1/projects/p1/chats/ch1/memory/mem1.md")
    assert layout.memory_dir("/root", loc) == Path(
        "/root/cases/c1/projects/p1/chats/ch1/memory"
    )


def test_path_helpers_validate_each_segment():
    with pytest.raises(InvalidSlugError):
        layout.note_path("/root", ChatLocation("..", "p", "c"), "n")
    with pytest.raises(InvalidSlugError):
        layout.note_path("/root", ChatLocation("c", "p", "ch"), "../escape")


def test_parse_note_path_roundtrips(tmp_path):
    loc = ChatLocation("caseA", "projB", "chatC")
    note_file = layout.note_path(tmp_path, loc, "note1")
    note_file.parent.mkdir(parents=True, exist_ok=True)
    note_file.write_text("x", encoding="utf-8")
    parsed = layout.parse_note_path(tmp_path, note_file)
    assert parsed.location == loc
    assert parsed.note_id == "note1"
    assert parsed.is_memory is False


def test_parse_note_path_detects_memory_notes(tmp_path):
    loc = ChatLocation("caseA", "projB", "chatC")
    mem_file = layout.memory_note_path(tmp_path, loc, "m9")
    mem_file.parent.mkdir(parents=True, exist_ok=True)
    mem_file.write_text("x", encoding="utf-8")
    parsed = layout.parse_note_path(tmp_path, mem_file)
    assert parsed.is_memory is True
    assert parsed.note_id == "m9"
    assert parsed.location == loc


def test_parse_note_path_rejects_outside_root(tmp_path):
    with pytest.raises(InvalidSlugError):
        layout.parse_note_path(tmp_path, "/etc/passwd.md")


def test_parse_note_path_roundtrips_chat_named_memory(tmp_path):
    # Regression: a chat literally named "memory" must still round-trip. Disambiguation
    # is by path depth, not by matching the trailing dir name against MEMORY_DIR.
    loc = ChatLocation("caseA", "projB", "memory")
    chat_note = layout.note_path(tmp_path, loc, "note1")
    parsed = layout.parse_note_path(tmp_path, chat_note)
    assert parsed.location == loc
    assert parsed.note_id == "note1"
    assert parsed.is_memory is False
    # And a memory note *inside* a chat named "memory" is still detected as a memory note.
    mem_note = layout.memory_note_path(tmp_path, loc, "m1")
    parsed_mem = layout.parse_note_path(tmp_path, mem_note)
    assert parsed_mem.location == loc
    assert parsed_mem.is_memory is True
    assert parsed_mem.note_id == "m1"


def test_path_for_note_location_interop():
    nl = NoteLocation(case="c1", project="p1", chat="ch1", note_id="n1")
    assert layout.path_for_note_location("/root", nl) == Path(
        "/root/cases/c1/projects/p1/chats/ch1/n1.md"
    )
    # matches the model's own relpath scheme
    assert str(layout.path_for_note_location("/root", nl)).endswith(nl.relpath)


def test_path_for_note_location_honours_is_memory():
    # A memory NoteLocation resolves under the chat's memory/ subfolder, consistent with
    # NoteLocation.relpath (otherwise WS5 reconcile would resolve the wrong path).
    nl = NoteLocation(case="c1", project="p1", chat="ch1", note_id="m1", is_memory=True)
    assert layout.path_for_note_location("/root", nl) == Path(
        "/root/cases/c1/projects/p1/chats/ch1/memory/m1.md"
    )
    assert str(layout.path_for_note_location("/root", nl)).endswith(nl.relpath)


def test_path_for_note_location_rejects_unsafe_filename():
    nl = NoteLocation(case="c1", project="p1", chat="ch1", note_id="n1", filename="../evil.md")
    with pytest.raises(InvalidSlugError):
        layout.path_for_note_location("/root", nl)


# ---------------------------------------------------------------------------
# Directory listing helpers (read-only)
# ---------------------------------------------------------------------------


def test_listing_helpers(tmp_path):
    layout.chat_dir(tmp_path, "c1", "p1", "ch1").mkdir(parents=True)
    layout.chat_dir(tmp_path, "c1", "p1", "ch2").mkdir(parents=True)
    layout.chat_dir(tmp_path, "c1", "p2", "ch1").mkdir(parents=True)
    assert layout.list_cases(tmp_path) == ["c1"]
    assert layout.list_projects(tmp_path, "c1") == ["p1", "p2"]
    assert layout.list_chats(tmp_path, "c1", "p1") == ["ch1", "ch2"]
    # empty / non-existent listings are empty, not errors
    assert layout.list_projects(tmp_path, "nope") == []


# ---------------------------------------------------------------------------
# Traversal: reading notes + BFS over the link graph
# ---------------------------------------------------------------------------


def _write_note(root: Path, loc: ChatLocation, note: Note, *, memory: bool = False) -> Path:
    path = (
        layout.memory_note_path(root, loc, note.id)
        if memory
        else layout.note_path(root, loc, note.id)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_note(note), encoding="utf-8")
    return path


def test_read_chat_notes_and_memory_notes(tmp_path):
    loc = ChatLocation("c", "p", "ch")
    n1 = Note.create(body="chat note one", id="n1")
    n2 = Note.create(body="chat note two", id="n2")
    m1 = Note.create(body="distilled memory", type=NoteType.memory, id="m1")
    _write_note(tmp_path, loc, n1)
    _write_note(tmp_path, loc, n2)
    _write_note(tmp_path, loc, m1, memory=True)

    chat_ids = {n.id for n in traversal.read_chat_notes(tmp_path, loc)}
    mem_ids = {n.id for n in traversal.read_memory_notes(tmp_path, loc)}
    assert chat_ids == {"n1", "n2"}  # memory note excluded from chat notes
    assert mem_ids == {"m1"}


def test_read_notes_on_empty_chat_returns_empty(tmp_path):
    loc = ChatLocation("c", "p", "ch")
    assert traversal.read_chat_notes(tmp_path, loc) == []
    assert traversal.read_memory_notes(tmp_path, loc) == []


def test_build_chat_graph_and_traverse(tmp_path):
    loc = ChatLocation("c", "p", "ch")
    a = Note.create(body="A links to B [[b]]", links=["b"], id="a")
    b = Note.create(body="B links to C [[c]]", links=["c"], id="b")
    c = Note.create(body="C is a leaf", links=[], id="c")
    for note in (a, b, c):
        _write_note(tmp_path, loc, note)

    graph = traversal.build_chat_graph(tmp_path, loc)
    assert graph.forward_links("a") == ["b"]
    assert graph.backlinks("c") == ["b"]

    forward = traversal.traverse(graph, "a", max_depth=2, direction="forward")
    assert [(v.note_id, v.depth) for v in forward] == [("a", 0), ("b", 1), ("c", 2)]

    depth1 = traversal.traverse(graph, "a", max_depth=1, direction="forward")
    assert {v.note_id for v in depth1} == {"a", "b"}

    backward = traversal.traverse(graph, "c", max_depth=2, direction="back")
    assert {v.note_id for v in backward} == {"c", "b", "a"}


def test_traverse_validates_arguments():
    graph = LinkGraph.from_edges({"a": []})
    with pytest.raises(ValueError):
        traversal.traverse(graph, "a", max_depth=-1)
    with pytest.raises(ValueError):
        traversal.traverse(graph, "a", direction="sideways")  # type: ignore[arg-type]


def test_gather_prior_context_orders_by_recency(tmp_path):
    loc = ChatLocation("c", "p", "ch")
    t0 = utcnow()
    older = Note.create(body="older memory", type=NoteType.memory, id="old", now=t0)
    newer = older.model_copy(update={"id": "new", "updated": _later(t0)})
    _write_note(tmp_path, loc, older, memory=True)
    _write_note(tmp_path, loc, newer, memory=True)

    ctx = traversal.gather_prior_context(tmp_path, loc)
    assert [n.id for n in ctx] == ["new", "old"]  # newest first

    limited = traversal.gather_prior_context(tmp_path, loc, max_notes=1)
    assert [n.id for n in limited] == ["new"]

    oldest_first = traversal.gather_prior_context(tmp_path, loc, newest_first=False)
    assert [n.id for n in oldest_first] == ["old", "new"]


def _later(ts):
    from datetime import timedelta

    return ts + timedelta(seconds=5)
