"""Tests for the Terra index tier (WS3): chunking, embedder, RRF fusion, retrieval.

Run with: ``python -m pytest tests/test_retrieval.py``
"""

from __future__ import annotations

import pytest

from terra.index.chunking import (
    DEFAULT_MAX_CHARS,
    Chunk,
    chunk_markdown,
)
from terra.index.embedder import (
    DEFAULT_EMBEDDING_DIM,
    Embedder,
    HashingEmbedder,
    cosine_similarity,
)

# --------------------------------------------------------------------------------------
# Structure-aware chunking
# --------------------------------------------------------------------------------------


def test_empty_input_yields_no_chunks() -> None:
    assert chunk_markdown("", note_id="n1") == []
    assert chunk_markdown("   \n\n  ", note_id="n1") == []


def test_preamble_before_first_header_becomes_level0_chunk() -> None:
    text = "Intro paragraph with no header.\n\n# Heading\n\nUnder heading."
    chunks = chunk_markdown(text, note_id="n1")
    assert chunks[0].level == 0
    assert chunks[0].heading_path == ()
    assert chunks[0].heading_anchor is None
    assert "Intro paragraph" in chunks[0].text


def test_no_headers_whole_note_is_one_chunk() -> None:
    text = "Just a plain note.\n\nWith two paragraphs."
    chunks = chunk_markdown(text, note_id="n1")
    assert len(chunks) == 1
    assert chunks[0].level == 0
    assert "two paragraphs" in chunks[0].text


def test_heading_breadcrumb_tracks_nesting() -> None:
    text = (
        "# Case\n\nTop body.\n\n"
        "## Background\n\nBackground body.\n\n"
        "### Findings\n\nFindings body.\n\n"
        "## Conclusion\n\nConclusion body.\n"
    )
    chunks = chunk_markdown(text, note_id="n1")
    by_anchor = {c.heading_anchor: c for c in chunks}
    assert by_anchor["Case"].heading_path == ("Case",)
    assert by_anchor["Background"].heading_path == ("Case", "Background")
    assert by_anchor["Findings"].heading_path == ("Case", "Background", "Findings")
    # Conclusion is a sibling of Background, so Findings drops out of the breadcrumb.
    assert by_anchor["Conclusion"].heading_path == ("Case", "Conclusion")
    assert by_anchor["Findings"].breadcrumb == "Case > Background > Findings"


def test_header_only_section_is_skipped_but_kept_in_breadcrumb() -> None:
    # "Parent" has no body of its own; it should not emit an empty chunk, but must
    # still appear in the child's breadcrumb.
    text = "# Parent\n\n## Child\n\nChild body only.\n"
    chunks = chunk_markdown(text, note_id="n1")
    assert [c.heading_anchor for c in chunks] == ["Child"]
    assert chunks[0].heading_path == ("Parent", "Child")


def test_hash_inside_code_fence_is_not_a_header() -> None:
    text = "# Real Heading\n\n```python\n# this is a comment, not a header\nx = 1\n```\n\nAfter code.\n"
    chunks = chunk_markdown(text, note_id="n1")
    # Exactly one header section; the '#' comment must stay inside its body.
    assert [c.heading_anchor for c in chunks] == ["Real Heading"]
    assert "# this is a comment" in chunks[0].text
    assert "After code." in chunks[0].text


def test_tilde_fence_is_respected() -> None:
    text = "# H\n\n~~~\n# not a header\n~~~\n\nbody\n"
    chunks = chunk_markdown(text, note_id="n1")
    assert [c.heading_anchor for c in chunks] == ["H"]
    assert "# not a header" in chunks[0].text


def test_closed_atx_header_title_is_stripped() -> None:
    text = "## Title ##\n\nbody\n"
    chunks = chunk_markdown(text, note_id="n1")
    assert chunks[0].heading_anchor == "Title"


def test_ordinals_are_dense_and_ordered() -> None:
    text = "# A\n\na\n\n# B\n\nb\n\n# C\n\nc\n"
    chunks = chunk_markdown(text, note_id="n1")
    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_chunk_ids_are_stable_and_deterministic() -> None:
    text = "# A\n\nbody a\n\n# B\n\nbody b\n"
    first = chunk_markdown(text, note_id="n1")
    second = chunk_markdown(text, note_id="n1")
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    # Different notes -> different ids for the same heading/ordinal.
    other = chunk_markdown(text, note_id="n2")
    assert first[0].chunk_id != other[0].chunk_id


def test_all_chunks_reference_note_as_parent() -> None:
    text = "# A\n\nbody\n"
    chunks = chunk_markdown(text, note_id="note-xyz")
    assert all(c.parent_id == "note-xyz" for c in chunks)
    assert all(c.note_id == "note-xyz" for c in chunks)


def test_char_offsets_locate_body_in_source() -> None:
    text = "# A\n\nHello world.\n"
    chunk = chunk_markdown(text, note_id="n1")[0]
    # The recorded span must contain the chunk text within the original source.
    assert "Hello world." in text[chunk.char_start : chunk.char_end]


def test_oversized_section_is_split_on_paragraph_boundaries() -> None:
    para = "word " * 60  # ~300 chars
    body = "\n\n".join([para] * 6)  # ~1800 chars, over the 1200 budget
    text = f"# Big\n\n{body}\n"
    chunks = chunk_markdown(text, note_id="n1", max_chars=600, overlap=50)
    assert len(chunks) > 1
    # Every split part keeps the same heading breadcrumb.
    assert all(c.heading_path == ("Big",) for c in chunks)
    assert all(len(c.text) <= 600 + 50 for c in chunks)


def test_invalid_params_raise() -> None:
    with pytest.raises(ValueError):
        chunk_markdown("x", note_id="n1", max_chars=0)
    with pytest.raises(ValueError):
        chunk_markdown("x", note_id="n1", max_chars=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_markdown("x", note_id="n1", max_chars=100, overlap=-1)


def test_chunk_is_frozen() -> None:
    chunk = chunk_markdown("# A\n\nbody\n", note_id="n1")[0]
    assert isinstance(chunk, Chunk)
    with pytest.raises(Exception):
        chunk.text = "mutated"  # type: ignore[misc]


def test_default_budget_constant_is_reasonable() -> None:
    # Guard against an accidental regression that floods the model with huge chunks.
    assert 256 <= DEFAULT_MAX_CHARS <= 2000


# --------------------------------------------------------------------------------------
# Embedder contract + fallback
# --------------------------------------------------------------------------------------


def test_hashing_embedder_satisfies_protocol() -> None:
    emb = HashingEmbedder()
    assert isinstance(emb, Embedder)
    assert emb.dim == DEFAULT_EMBEDDING_DIM


def test_hashing_embedder_is_deterministic() -> None:
    emb = HashingEmbedder()
    a = emb.embed_query("the quick brown fox")
    b = emb.embed_query("the quick brown fox")
    assert a == b
    assert len(a) == emb.dim


def test_hashing_embedder_vectors_are_unit_norm() -> None:
    emb = HashingEmbedder()
    [vec] = emb.embed_documents(["hello world"])
    norm = sum(x * x for x in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-9


def test_empty_text_embeds_to_zero_vector() -> None:
    emb = HashingEmbedder()
    vec = emb.embed_query("")
    assert all(x == 0.0 for x in vec)


def test_shared_tokens_give_higher_similarity_than_disjoint() -> None:
    emb = HashingEmbedder()
    q = emb.embed_query("contract liability indemnification clause")
    near = emb.embed_documents(["liability and indemnification under the contract"])[0]
    far = emb.embed_documents(["the weather today is sunny and warm"])[0]
    assert cosine_similarity(q, near) > cosine_similarity(q, far)


def test_cosine_similarity_dimension_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


def test_cosine_similarity_zero_vector_is_zero() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_hashing_embedder_rejects_bad_dim() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
