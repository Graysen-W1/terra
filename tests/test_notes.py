"""Tests for the markdown note format and link graph (WS2: notes.py + links.py)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from terra.core import notes
from terra.core.links import LinkGraph, extract_links
from terra.core.models import Note, NoteType, SourceKind, SourceRef, compute_content_hash
from terra.core.notes import (
    NoteParseError,
    heading_breadcrumbs,
    iter_sections,
    parse_note,
    serialize_note,
    split_frontmatter,
)

# ---------------------------------------------------------------------------
# Frontmatter parse / serialize roundtrip
# ---------------------------------------------------------------------------


def _sample_note() -> Note:
    return Note.create(
        body="# Title\n\nBody with a [[other-note]] link.\n",
        type=NoteType.decision,
        tags=["alpha", "beta"],
        links=["other-note"],
        source_refs=[SourceRef(path="assets/contract.pdf", kind=SourceKind.file, locator="p.3")],
        title="A decision",
        id="00000000-0000-7000-8000-000000000001",
    )


def test_roundtrip_preserves_all_fields():
    note = _sample_note()
    text = serialize_note(note)
    parsed = parse_note(text)
    assert parsed == note


def test_roundtrip_preserves_body_verbatim():
    note = Note.create(body="line one\n\n  indented\n- bullet\n", title=None)
    parsed = parse_note(serialize_note(note))
    assert parsed.body == note.body


def test_serialize_starts_with_frontmatter_fence_and_excludes_body():
    note = _sample_note()
    text = serialize_note(note)
    assert text.startswith("---\n")
    fm, body = split_frontmatter(text)
    assert "body" not in fm
    assert fm["id"] == note.id
    assert fm["type"] == "decision"  # enum rendered as its value
    assert body == note.body


def test_parse_note_attaches_body_and_trusts_stored_hash():
    note = _sample_note()
    parsed = parse_note(serialize_note(note))
    assert parsed.content_hash == note.content_hash
    assert parsed.hash_matches()


def test_parse_does_not_recompute_hash_so_tampering_is_detectable():
    note = _sample_note()
    text = serialize_note(note)
    tampered = text.replace("Body with", "Tampered body with")
    parsed = parse_note(tampered)
    # Stored hash is preserved as-is, so the integrity check fails loudly.
    assert not parsed.hash_matches()


def test_unicode_roundtrip():
    note = Note.create(body="café — naïve — 漢字 — 🌺\n", tags=["café"])
    parsed = parse_note(serialize_note(note))
    assert parsed.body == note.body
    assert parsed.tags == ["café"]


def test_canonical_body_roundtrips_and_hash_is_line_ending_stable():
    # Note.create canonicalizes the body (LF, single trailing newline); the same logical
    # content must hash identically regardless of CRLF / extra trailing newlines, and the
    # serialized canonical body must roundtrip byte-for-byte.
    crlf = Note.create(body="line\r\ntwo\r\n\r\n")
    lf = Note.create(body="line\ntwo")
    assert crlf.body == "line\ntwo\n"
    assert crlf.content_hash == lf.content_hash
    assert parse_note(serialize_note(crlf)).body == crlf.body


def test_serialize_canonicalizes_body_on_disk():
    # Even a note assembled with a non-canonical body (e.g. via model_validate, bypassing
    # Note.create) is serialized with the canonical single trailing newline.
    note = Note.model_validate(
        {
            **_sample_note().frontmatter(),
            "body": "no trailing newline",
        }
    )
    text = serialize_note(note)
    assert text.endswith("no trailing newline\n")
    assert not text.endswith("no trailing newline\n\n")


# ---------------------------------------------------------------------------
# split_frontmatter error handling (no silent failures)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "no frontmatter at all",
        "---\nid: x\nno closing fence",
        "---\n- a\n- b\n---\nbody",  # sequence, not a mapping
    ],
)
def test_split_frontmatter_rejects_malformed(bad):
    with pytest.raises(NoteParseError):
        split_frontmatter(bad)


def test_parse_rejects_unknown_frontmatter_key():
    # Note is extra="forbid": a stray key must fail rather than be dropped.
    text = (
        "---\nid: x\nbogus: 1\ncontent_hash: sha256:00\n"
        "created: 2026-01-01T00:00:00Z\nupdated: 2026-01-01T00:00:00Z\n---\nbody"
    )
    with pytest.raises(ValidationError):
        parse_note(text)


def test_crlf_is_normalised_on_parse():
    fm, body = split_frontmatter("---\r\nid: x\r\n---\r\nline1\r\nline2")
    assert fm == {"id": "x"}
    assert body == "line1\nline2"


# ---------------------------------------------------------------------------
# content_hash (delegates to the canonical model hash)
# ---------------------------------------------------------------------------


def test_content_hash_is_canonical_prefixed_form():
    assert notes.compute_content_hash("abc") == compute_content_hash("abc")
    assert notes.compute_content_hash("abc").startswith("sha256:")


def test_verify_content_hash():
    body = "some body\n"
    assert notes.verify_content_hash(body, compute_content_hash(body))
    assert not notes.verify_content_hash(body, "sha256:deadbeef")


# ---------------------------------------------------------------------------
# Heading / section structure (ATX headings as breadcrumbs + chunk boundaries)
# ---------------------------------------------------------------------------


def test_iter_sections_builds_breadcrumb_hierarchy():
    body = "# Top\nintro\n## Sub A\naaa\n## Sub B\nbbb\n### Deep\nddd\n"
    breadcrumbs = heading_breadcrumbs(body)
    assert breadcrumbs == [
        ("Top",),
        ("Top", "Sub A"),
        ("Top", "Sub B"),
        ("Top", "Sub B", "Deep"),
    ]


def test_iter_sections_captures_section_body_and_line():
    body = "# A\nalpha\n## B\nbeta\ngamma\n"
    sections = iter_sections(body)
    assert sections[0].title == "A" and sections[0].body == "alpha"
    assert sections[1].title == "B" and sections[1].body == "beta\ngamma"
    assert sections[0].line == 0 and sections[1].line == 2


def test_iter_sections_ignores_headings_in_code_fences():
    body = "# Real\ntext\n```\n# not a heading\n```\n## Also Real\n"
    titles = [s.title for s in iter_sections(body)]
    assert titles == ["Real", "Also Real"]


def test_iter_sections_skips_preamble_before_first_heading():
    assert iter_sections("no heading here, just prose") == []


# ---------------------------------------------------------------------------
# Link extraction
# ---------------------------------------------------------------------------


def test_extract_links_dedupes_in_order_with_aliases_and_anchors():
    body = "See [[note-a]], [[note-b|the B note]], [[note-c#heading]], and [[note-a]] again."
    assert extract_links(body) == ["note-a", "note-b", "note-c"]


def test_extract_links_ignores_code_spans():
    body = "inline `[[skip-me]]` and\n```\n[[fenced-skip]]\n```\nbut [[keep-me]] counts"
    assert extract_links(body) == ["keep-me"]


def test_extract_links_empty():
    assert extract_links("no links here") == []


# ---------------------------------------------------------------------------
# LinkGraph: forward links, backlinks, neighbours, broken links
# ---------------------------------------------------------------------------


def test_link_graph_forward_and_backlinks():
    graph = LinkGraph.from_edges({"a": ["b", "c"], "b": ["c"], "c": []})
    assert graph.forward_links("a") == ["b", "c"]
    assert graph.backlinks("c") == ["a", "b"]
    assert graph.backlinks("a") == []
    assert graph.neighbors("b") == {"a", "c"}


def test_link_graph_from_notes_uses_frontmatter_links():
    a = Note.create(body="x", links=["b"], id="a")
    b = Note.create(body="y", links=[], id="b")
    graph = LinkGraph.from_notes([a, b])
    assert graph.forward_links("a") == ["b"]
    assert graph.backlinks("b") == ["a"]


def test_link_graph_detects_broken_links():
    graph = LinkGraph.from_edges({"a": ["missing", "b"], "b": []})
    assert graph.broken_links() == [("a", "missing")]


def test_link_graph_add_node_is_idempotent_on_duplicate_links():
    graph = LinkGraph()
    graph.add_node("a", ["b", "b"])
    assert graph.forward_links("a") == ["b"]
    assert graph.backlinks("b") == ["a"]
