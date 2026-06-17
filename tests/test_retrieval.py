"""Tests for the Terra index tier (WS3): chunking, embedder, RRF fusion, retrieval.

Run with: ``python -m pytest tests/test_retrieval.py``
"""

from __future__ import annotations

import asyncio

import pytest

from terra.core.interfaces import MetadataStore, VectorIndex
from terra.core.models import (
    Chunk,
    EmbeddedChunk,
    IndexStatus,
    LedgerEntry,
    Note,
    NoteLocation,
    Provenance,
    ReindexJob,
    RetrievalChannel,
    RetrievalFilter,
    ScoredChunk,
    SearchResult,
)
from terra.index.chunking import (
    DEFAULT_MAX_CHARS,
    chunk_markdown,
)
from terra.index.embedder import (
    DEFAULT_EMBEDDING_DIM,
    Embedder,
    HashingEmbedder,
    cosine_similarity,
)
from terra.index.reindex import Reindexer
from terra.index.retrieval import (
    DEFAULT_RRF_K,
    HybridRetriever,
    fuse_dense_and_keyword,
    reciprocal_rank_fusion,
)


def _anchors(chunks: list[Chunk]) -> list[str | None]:
    """Last heading title (marker stripped) for each chunk, or None for preamble."""
    return [c.heading_breadcrumb[-1].lstrip("# ") if c.heading_breadcrumb else None for c in chunks]

# --------------------------------------------------------------------------------------
# Structure-aware chunking
# --------------------------------------------------------------------------------------


def test_empty_input_yields_no_chunks() -> None:
    assert chunk_markdown("", note_id="n1") == []
    assert chunk_markdown("   \n\n  ", note_id="n1") == []


def test_preamble_before_first_header_becomes_level0_chunk() -> None:
    text = "Intro paragraph with no header.\n\n# Heading\n\nUnder heading."
    chunks = chunk_markdown(text, note_id="n1")
    assert chunks[0].heading_breadcrumb == []
    assert "Intro paragraph" in chunks[0].text


def test_no_headers_whole_note_is_one_chunk() -> None:
    text = "Just a plain note.\n\nWith two paragraphs."
    chunks = chunk_markdown(text, note_id="n1")
    assert len(chunks) == 1
    assert chunks[0].heading_breadcrumb == []
    assert "two paragraphs" in chunks[0].text


def test_heading_breadcrumb_tracks_nesting() -> None:
    text = (
        "# Case\n\nTop body.\n\n"
        "## Background\n\nBackground body.\n\n"
        "### Findings\n\nFindings body.\n\n"
        "## Conclusion\n\nConclusion body.\n"
    )
    chunks = chunk_markdown(text, note_id="n1")
    by_anchor = {c.heading_breadcrumb[-1]: c for c in chunks}
    # Breadcrumbs carry markdown markers (outermost first), so header level is implicit.
    assert by_anchor["# Case"].heading_breadcrumb == ["# Case"]
    assert by_anchor["## Background"].heading_breadcrumb == ["# Case", "## Background"]
    assert by_anchor["### Findings"].heading_breadcrumb == [
        "# Case",
        "## Background",
        "### Findings",
    ]
    # Conclusion is a sibling of Background, so Findings drops out of the breadcrumb.
    assert by_anchor["## Conclusion"].heading_breadcrumb == ["# Case", "## Conclusion"]


def test_header_only_section_is_skipped_but_kept_in_breadcrumb() -> None:
    # "Parent" has no body of its own; it should not emit an empty chunk, but must
    # still appear in the child's breadcrumb.
    text = "# Parent\n\n## Child\n\nChild body only.\n"
    chunks = chunk_markdown(text, note_id="n1")
    assert _anchors(chunks) == ["Child"]
    assert chunks[0].heading_breadcrumb == ["# Parent", "## Child"]


def test_hash_inside_code_fence_is_not_a_header() -> None:
    text = (
        "# Real Heading\n\n```python\n# this is a comment, not a header\n"
        "x = 1\n```\n\nAfter code.\n"
    )
    chunks = chunk_markdown(text, note_id="n1")
    # Exactly one header section; the '#' comment must stay inside its body.
    assert _anchors(chunks) == ["Real Heading"]
    assert "# this is a comment" in chunks[0].text
    assert "After code." in chunks[0].text


def test_tilde_fence_is_respected() -> None:
    text = "# H\n\n~~~\n# not a header\n~~~\n\nbody\n"
    chunks = chunk_markdown(text, note_id="n1")
    assert _anchors(chunks) == ["H"]
    assert "# not a header" in chunks[0].text


def test_closed_atx_header_title_is_stripped() -> None:
    text = "## Title ##\n\nbody\n"
    chunks = chunk_markdown(text, note_id="n1")
    assert chunks[0].heading_breadcrumb == ["## Title"]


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


def test_all_chunks_reference_their_note() -> None:
    text = "# A\n\nbody\n"
    chunks = chunk_markdown(text, note_id="note-xyz")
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
    assert all(c.heading_breadcrumb == ["# Big"] for c in chunks)
    assert all(len(c.text) <= 600 + 50 for c in chunks)


def test_invalid_params_raise() -> None:
    with pytest.raises(ValueError):
        chunk_markdown("x", note_id="n1", max_chars=0)
    with pytest.raises(ValueError):
        chunk_markdown("x", note_id="n1", max_chars=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_markdown("x", note_id="n1", max_chars=100, overlap=-1)


def test_emits_canonical_chunk_type() -> None:
    chunk = chunk_markdown("# A\n\nbody\n", note_id="n1")[0]
    assert isinstance(chunk, Chunk)
    # Canonical contract fields are populated.
    assert chunk.chunk_id and chunk.note_id == "n1"
    assert chunk.ordinal == 0
    assert chunk.char_start is not None and chunk.char_end is not None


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


# --------------------------------------------------------------------------------------
# RRF fusion (pure functions)
# --------------------------------------------------------------------------------------


def test_rrf_constant_is_60() -> None:
    assert DEFAULT_RRF_K == 60


def test_rrf_rewards_agreement_across_channels() -> None:
    # 'b' appears in both lists, so it should outscore items appearing in only one.
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]
    # 'a' (rank 1) beats 'c' (rank 2) within their single channel.
    assert scores["a"] > scores["c"]


def test_rrf_empty_input() -> None:
    assert reciprocal_rank_fusion([]) == {}
    assert reciprocal_rank_fusion([[], []]) == {}


def test_rrf_weights_scale_channels() -> None:
    unweighted = reciprocal_rank_fusion([["a"], ["b"]], k=60)
    assert unweighted["a"] == unweighted["b"]
    weighted = reciprocal_rank_fusion([["a"], ["b"]], k=60, weights=[2.0, 1.0])
    assert weighted["a"] > weighted["b"]


def test_rrf_invalid_k_raises() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


def test_rrf_weights_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])


# --------------------------------------------------------------------------------------
# Fusion to SearchResults
# --------------------------------------------------------------------------------------


def _prov(note_id: str, **kw: object) -> Provenance:
    return Provenance(
        note_id=note_id,
        file_path=f"cases/c/projects/p/chats/ch/{note_id}.md",
        **kw,
    )


def _dense(note_id: str, chunk_id: str, score: float, text: str = "dense body text") -> ScoredChunk:
    return ScoredChunk(
        chunk_id=chunk_id,
        note_id=note_id,
        score=score,
        channel=RetrievalChannel.dense,
        text=text,
        provenance=_prov(note_id, heading_breadcrumb=["# Heading"], chunk_id=chunk_id),
    )


def _kw(note_id: str, score: float, snippet: str = "keyword snippet") -> SearchResult:
    return SearchResult(
        note_id=note_id,
        score=score,
        provenance=_prov(note_id),
        snippet=snippet,
        matched_channels=[RetrievalChannel.keyword],
    )


def test_fusion_note_in_both_channels_outranks_single_channel() -> None:
    dense = [_dense("n1", "c1", 0.9), _dense("n2", "c2", 0.8)]
    keyword = [_kw("n1", 5.0), _kw("n3", 4.0)]
    results = fuse_dense_and_keyword(dense, keyword, limit=10)
    top = results[0]
    assert top.note_id == "n1"
    assert set(top.matched_channels) == {RetrievalChannel.dense, RetrievalChannel.keyword}


def test_fusion_prefers_dense_provenance_when_present() -> None:
    results = fuse_dense_and_keyword([_dense("n1", "c1", 0.9)], [_kw("n1", 5.0)], limit=10)
    prov = results[0].provenance
    assert prov.chunk_id == "c1"
    assert prov.heading_breadcrumb == ["# Heading"]


def test_fusion_keyword_only_note_uses_keyword_provenance() -> None:
    results = fuse_dense_and_keyword([], [_kw("n9", 3.0)], limit=10)
    assert len(results) == 1
    assert results[0].matched_channels == [RetrievalChannel.keyword]
    assert results[0].provenance.chunk_id is None


def test_fusion_collapses_multiple_chunks_per_note() -> None:
    # Two chunks of the same note in the dense leg -> one fused note-level result.
    dense = [_dense("n1", "c1", 0.9), _dense("n1", "c2", 0.7)]
    results = fuse_dense_and_keyword(dense, [], limit=10)
    assert [r.note_id for r in results] == ["n1"]
    # The note's best (first) chunk supplies provenance.
    assert results[0].provenance.chunk_id == "c1"


def test_fusion_respects_limit_and_is_deterministic() -> None:
    dense = [_dense(f"n{i}", f"c{i}", 1.0 - i * 0.1) for i in range(5)]
    results = fuse_dense_and_keyword(dense, [], limit=3)
    assert len(results) == 3
    # Deterministic ordering: scores descending.
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_fusion_empty_inputs() -> None:
    assert fuse_dense_and_keyword([], [], limit=10) == []


# --------------------------------------------------------------------------------------
# In-memory fakes for the storage interfaces (test doubles)
# --------------------------------------------------------------------------------------


class _FakeVectorIndex(VectorIndex):
    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM, *, fail_upsert: bool = False) -> None:
        self._dim = dim
        self.store: dict[str, list[EmbeddedChunk]] = {}
        self.search_results: list[ScoredChunk] = []
        self.cleared = False
        self.last_search_filters: RetrievalFilter | None = None
        self.last_search_note_ids: list[str] | None = None
        self.search_called = False
        self._fail_upsert = fail_upsert

    async def initialize(self) -> None:  # pragma: no cover - trivial
        return None

    async def close(self) -> None:  # pragma: no cover - trivial
        return None

    @property
    def embedding_dim(self) -> int:
        return self._dim

    async def upsert_note_chunks(self, note_id, chunks):  # type: ignore[no-untyped-def]
        if self._fail_upsert:
            raise RuntimeError("simulated index failure")
        self.store[note_id] = list(chunks)

    async def delete_note(self, note_id):  # type: ignore[no-untyped-def]
        self.store.pop(note_id, None)

    async def clear(self) -> None:
        self.store.clear()
        self.cleared = True

    async def search(  # type: ignore[no-untyped-def]
        self, query_vector, *, note_ids=None, filters=None, limit=20
    ):
        self.search_called = True
        self.last_search_filters = filters
        self.last_search_note_ids = note_ids
        return list(self.search_results)[:limit]

    async def count(self) -> int:
        return sum(len(v) for v in self.store.values())


_StatusCall = tuple[str, IndexStatus, str | None, str | None, int | None, str | None]


class _FakeMetadataStore(MetadataStore):
    def __init__(self) -> None:
        self.keyword_results: list[SearchResult] = []
        self.status_calls: list[_StatusCall] = []
        self.completed: list[tuple[str, str]] = []
        self.ledger_entries: list[LedgerEntry] = []
        self.jobs: list[ReindexJob] = []
        self.last_keyword_filters: RetrievalFilter | None = None
        self.ledger_lookups: list[str] = []

    async def initialize(self) -> None:  # pragma: no cover - trivial
        return None

    async def close(self) -> None:  # pragma: no cover - trivial
        return None

    def transaction(self):  # type: ignore[no-untyped-def]  # pragma: no cover - unused here
        raise NotImplementedError

    async def acquire_lock(self, note_id, owner, *, ttl_seconds):  # type: ignore[no-untyped-def]  # pragma: no cover
        raise NotImplementedError

    async def refresh_lock(self, lock, *, ttl_seconds):  # type: ignore[no-untyped-def]  # pragma: no cover
        raise NotImplementedError

    async def release_lock(self, lock):  # type: ignore[no-untyped-def]  # pragma: no cover
        raise NotImplementedError

    async def reclaim_expired_locks(self, *, now=None):  # type: ignore[no-untyped-def]  # pragma: no cover
        raise NotImplementedError

    async def get_ledger_entry(self, note_id):  # type: ignore[no-untyped-def]
        self.ledger_lookups.append(note_id)
        return next((e for e in self.ledger_entries if e.note_id == note_id), None)

    async def list_ledger_entries(self, *, scope=None, statuses=None):  # type: ignore[no-untyped-def]
        return list(self.ledger_entries)

    async def set_index_status(  # type: ignore[no-untyped-def]
        self,
        note_id,
        status,
        *,
        indexed_hash=None,
        embedder_model=None,
        embedder_dim=None,
        error=None,
    ):
        self.status_calls.append(
            (note_id, status, indexed_hash, embedder_model, embedder_dim, error)
        )

    async def next_reindex_batch(self, *, limit):  # type: ignore[no-untyped-def]
        batch = self.jobs[:limit]
        self.jobs = self.jobs[limit:]
        return batch

    async def complete_reindex(self, note_id, content_hash):  # type: ignore[no-untyped-def]
        self.completed.append((note_id, content_hash))

    async def tombstone(self, note_id, *, now=None):  # type: ignore[no-untyped-def]  # pragma: no cover
        raise NotImplementedError

    async def keyword_search(self, query, *, filters=None, limit=20):  # type: ignore[no-untyped-def]
        self.last_keyword_filters = filters
        return list(self.keyword_results)[:limit]


class _FakeNoteLoader:
    def __init__(self, notes: dict[str, Note]) -> None:
        self.notes = notes

    async def load_note(self, note_id: str) -> Note | None:
        return self.notes.get(note_id)


# --------------------------------------------------------------------------------------
# HybridRetriever (async, driven via asyncio.run)
# --------------------------------------------------------------------------------------


def test_hybrid_retriever_fuses_both_legs() -> None:
    index = _FakeVectorIndex()
    index.search_results = [_dense("n1", "c1", 0.9)]
    store = _FakeMetadataStore()
    store.keyword_results = [_kw("n1", 5.0), _kw("n2", 4.0)]
    retriever = HybridRetriever(index, store, HashingEmbedder())

    results = asyncio.run(retriever.search("liability clause"))
    assert results[0].note_id == "n1"
    assert set(results[0].matched_channels) == {RetrievalChannel.dense, RetrievalChannel.keyword}


def test_hybrid_retriever_resolves_scope_to_allowlist_for_dense_leg() -> None:
    # Option A: scope is resolved relationally into a note-id allowlist passed to the
    # dense leg; the keyword leg applies the same filter relationally.
    index = _FakeVectorIndex()
    store = _FakeMetadataStore()
    loc = NoteLocation(case="acme", project="p", chat="ch", note_id="n1")
    store.ledger_entries = [
        LedgerEntry(note_id="n1", location=loc, content_hash="sha256:abc"),
    ]
    retriever = HybridRetriever(index, store, HashingEmbedder())
    flt = RetrievalFilter(case="acme", tags=["privileged"])

    asyncio.run(retriever.search("anything", filters=flt))
    assert index.last_search_note_ids == ["n1"]
    assert store.last_keyword_filters is flt


def test_hybrid_retriever_unscoped_query_searches_whole_index() -> None:
    index = _FakeVectorIndex()
    store = _FakeMetadataStore()
    retriever = HybridRetriever(index, store, HashingEmbedder())

    asyncio.run(retriever.search("anything"))
    # No filter -> no allowlist; the dense leg searches the entire index.
    assert index.search_called is True
    assert index.last_search_note_ids is None


def test_hybrid_retriever_empty_scope_skips_dense_leg() -> None:
    # A scope that matches no notes must not run an unbounded dense search.
    index = _FakeVectorIndex()
    index.search_results = [_dense("should-not-appear", "c", 0.9)]
    store = _FakeMetadataStore()  # empty ledger -> empty allowlist
    retriever = HybridRetriever(index, store, HashingEmbedder())

    results = asyncio.run(retriever.search("q", filters=RetrievalFilter(case="empty")))
    assert index.search_called is False
    assert results == []


def test_hybrid_retriever_blank_query_raises() -> None:
    retriever = HybridRetriever(_FakeVectorIndex(), _FakeMetadataStore(), HashingEmbedder())
    with pytest.raises(ValueError):
        asyncio.run(retriever.search("   "))


def test_hybrid_retriever_dim_mismatch_raises() -> None:
    index = _FakeVectorIndex(dim=128)
    retriever = HybridRetriever(index, _FakeMetadataStore(), HashingEmbedder(dim=384))
    with pytest.raises(ValueError):
        asyncio.run(retriever.search("q"))


def test_hybrid_retriever_rejects_bad_rrf_k() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(_FakeVectorIndex(), _FakeMetadataStore(), HashingEmbedder(), rrf_k=0)


def test_hybrid_retriever_enriches_provenance_from_ledger() -> None:
    # The vector index cannot supply file_path/git_rev; the retriever fills them from the
    # authoritative ledger so every result carries full provenance (DoD requirement).
    index = _FakeVectorIndex()
    index.search_results = [_dense("n1", "c1", 0.9)]
    store = _FakeMetadataStore()
    loc = NoteLocation(case="acme", project="p", chat="ch", note_id="n1")
    store.ledger_entries = [
        LedgerEntry(note_id="n1", location=loc, content_hash="sha256:x", git_rev="deadbeef"),
    ]
    retriever = HybridRetriever(index, store, HashingEmbedder())

    results = asyncio.run(retriever.search("liability"))
    prov = results[0].provenance
    assert prov.file_path == loc.relpath  # cases/acme/projects/p/chats/ch/n1.md
    assert prov.git_rev == "deadbeef"
    # Heading breadcrumb + chunk id from the dense chunk are preserved.
    assert prov.chunk_id == "c1"
    assert prov.heading_breadcrumb == ["# Heading"]


def test_provenance_enrichment_one_lookup_per_distinct_note() -> None:
    # Two chunks of the same note must not cause two ledger lookups.
    index = _FakeVectorIndex()
    index.search_results = [_dense("n1", "c1", 0.9), _dense("n1", "c2", 0.8)]
    store = _FakeMetadataStore()
    loc = NoteLocation(case="c", project="p", chat="ch", note_id="n1")
    store.ledger_entries = [LedgerEntry(note_id="n1", location=loc, content_hash="sha256:x")]
    retriever = HybridRetriever(index, store, HashingEmbedder())

    results = asyncio.run(retriever.search("q"))
    assert [r.note_id for r in results] == ["n1"]
    assert store.ledger_lookups == ["n1"]  # exactly one lookup for the single distinct note


def test_provenance_enrichment_keeps_existing_when_no_ledger_entry() -> None:
    # Defensive: a note with no ledger row keeps its provenance rather than crashing.
    index = _FakeVectorIndex()
    index.search_results = [_dense("n1", "c1", 0.9)]
    store = _FakeMetadataStore()  # empty ledger
    retriever = HybridRetriever(index, store, HashingEmbedder())

    results = asyncio.run(retriever.search("q"))
    assert results[0].provenance.file_path == "cases/c/projects/p/chats/ch/n1.md"


# --------------------------------------------------------------------------------------
# Reindexer (async, driven via asyncio.run)
# --------------------------------------------------------------------------------------


def _make_note(note_id: str, body: str) -> Note:
    return Note.create(body=body, id=note_id)


def test_reindex_note_chunks_embeds_and_marks_indexed() -> None:
    note = _make_note("n1", "# Title\n\nSome indexable body text here.\n")
    index = _FakeVectorIndex()
    store = _FakeMetadataStore()
    reindexer = Reindexer(index, store, HashingEmbedder(), _FakeNoteLoader({"n1": note}))

    result = asyncio.run(reindexer.reindex_note("n1"))
    assert result.ok
    assert result.chunks >= 1
    # Vectors were upserted for the note.
    assert "n1" in index.store
    assert all(isinstance(ec, EmbeddedChunk) for ec in index.store["n1"])
    # Status transitioned indexing -> indexed, recording the content hash + embedder.
    statuses = [c[1] for c in store.status_calls]
    assert IndexStatus.indexing in statuses
    indexed_call = next(c for c in store.status_calls if c[1] is IndexStatus.indexed)
    assert indexed_call[2] == note.content_hash  # indexed_hash
    assert indexed_call[3] == HashingEmbedder().model_id  # embedder_model
    assert indexed_call[4] == 384  # embedder_dim


def test_reindex_note_missing_markdown_marks_failed() -> None:
    index = _FakeVectorIndex()
    store = _FakeMetadataStore()
    reindexer = Reindexer(index, store, HashingEmbedder(), _FakeNoteLoader({}))

    result = asyncio.run(reindexer.reindex_note("ghost"))
    assert result.status is IndexStatus.failed
    assert "not found" in (result.error or "")
    assert any(c[1] is IndexStatus.failed for c in store.status_calls)


def test_reindex_note_upsert_failure_is_recorded_not_swallowed() -> None:
    note = _make_note("n1", "# T\n\nbody\n")
    index = _FakeVectorIndex(fail_upsert=True)
    store = _FakeMetadataStore()
    reindexer = Reindexer(index, store, HashingEmbedder(), _FakeNoteLoader({"n1": note}))

    result = asyncio.run(reindexer.reindex_note("n1"))
    assert result.status is IndexStatus.failed
    failed_call = next(c for c in store.status_calls if c[1] is IndexStatus.failed)
    assert "simulated index failure" in (failed_call[5] or "")


def test_reindex_dim_mismatch_raises_not_marks_failed() -> None:
    note = _make_note("n1", "# T\n\nbody\n")
    index = _FakeVectorIndex(dim=128)
    store = _FakeMetadataStore()
    reindexer = Reindexer(index, store, HashingEmbedder(dim=384), _FakeNoteLoader({"n1": note}))
    with pytest.raises(ValueError):
        asyncio.run(reindexer.reindex_note("n1"))


def test_run_once_completes_only_successful_jobs() -> None:
    good = _make_note("good", "# G\n\nbody\n")
    index = _FakeVectorIndex()
    store = _FakeMetadataStore()
    store.jobs = [
        ReindexJob(note_id="good", content_hash=good.content_hash),
        ReindexJob(note_id="ghost", content_hash="sha256:deadbeef"),
    ]
    reindexer = Reindexer(index, store, HashingEmbedder(), _FakeNoteLoader({"good": good}))

    summary = asyncio.run(reindexer.run_once())
    assert summary.processed == 2
    assert summary.indexed == 1
    assert summary.failed == 1
    # Only the successful note's job is removed from the queue.
    assert store.completed == [("good", good.content_hash)]


def test_rebuild_all_clears_then_reindexes_non_tombstones() -> None:
    n1 = _make_note("n1", "# A\n\nbody a\n")
    n2 = _make_note("n2", "# B\n\nbody b\n")
    index = _FakeVectorIndex()
    store = _FakeMetadataStore()
    loc = NoteLocation(case="c", project="p", chat="ch", note_id="x")
    store.ledger_entries = [
        LedgerEntry(note_id="n1", location=loc.model_copy(update={"note_id": "n1"}),
                    content_hash=n1.content_hash, index_status=IndexStatus.indexed),
        LedgerEntry(note_id="n2", location=loc.model_copy(update={"note_id": "n2"}),
                    content_hash=n2.content_hash, index_status=IndexStatus.stale),
        LedgerEntry(note_id="dead", location=loc.model_copy(update={"note_id": "dead"}),
                    content_hash="sha256:00", index_status=IndexStatus.tombstone),
    ]
    reindexer = Reindexer(index, store, HashingEmbedder(), _FakeNoteLoader({"n1": n1, "n2": n2}))

    summary = asyncio.run(reindexer.rebuild_all())
    assert index.cleared is True
    # The tombstoned note is skipped; the two live notes are re-indexed.
    assert summary.processed == 2
    assert summary.indexed == 2
    assert set(index.store.keys()) == {"n1", "n2"}
