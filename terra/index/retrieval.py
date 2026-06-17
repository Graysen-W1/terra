"""Hybrid retrieval: dense + lexical, fused with Reciprocal Rank Fusion.

Terra retrieves over three signals, each doing what it is good at:

1. **Dense** (the :class:`~terra.core.interfaces.VectorIndex`) — semantic similarity
   over structure-aware chunks. Recovers paraphrase/synonym matches.
2. **Lexical / BM25** (the :class:`~terra.core.interfaces.MetadataStore` FTS leg) —
   exact-term matches (case names, statute cites, docket numbers) that dense vectors
   paraphrase away. The literature is consistent that lexical + dense beats either
   alone by 5–18% on exactly the out-of-domain / exact-citation text Terra targets.
3. **Metadata pre-filter** (case / project / chat / tags / type / date) — resolved in
   the **relational tier, which is authoritative for scope** (Option A): the vector
   index does NOT store scope (that would be a second source of scope truth — drift and
   a cross-tenant leak risk). For a scoped query, this retriever resolves the
   :class:`~terra.core.models.RetrievalFilter` into the allowed note ids via the
   :class:`~terra.core.interfaces.MetadataStore`, then passes that allowlist to the dense
   leg as ``note_ids``; the keyword leg applies the same filter relationally. The two legs
   only ever rank candidates already inside the caller's scope, and hard filters never
   collapse pure-ANN recall because filtering happens before the ANN search, not after.

The legs are fused with **Reciprocal Rank Fusion** (RRF, k=60): rank-based, scale-free,
and parameter-light, so we never have to reconcile a cosine score against a BM25 score.
Every fused result is a :class:`~terra.core.models.SearchResult` carrying full
**provenance** (file path + git rev + note id + heading breadcrumb) — auditability is
the moat, so a result is only useful if you can point at exactly where it came from.

A deliberate caveat baked into the defaults: the structure-aware-chunking advantage is
concentrated at the *top* of the ranking and can invert at large K, so retrieval defaults
keep K **modest** and rely on small-to-big expansion (precise child hit → its note) rather
than flooding the model with chunks.
"""

from __future__ import annotations

from collections.abc import Sequence

from terra.core.interfaces import MetadataStore, VectorIndex
from terra.core.models import (
    LedgerEntry,
    Provenance,
    RetrievalChannel,
    RetrievalFilter,
    ScoredChunk,
    SearchResult,
)
from terra.index.embedder import Embedder

# RRF damping constant. 60 is the value from the original Cormack et al. paper and the
# de-facto default across Elastic/Qdrant/Weaviate; larger k flattens the contribution of
# top ranks, smaller k sharpens it.
DEFAULT_RRF_K = 60

# Final fused results returned by default. Kept modest on purpose (see module docstring).
DEFAULT_LIMIT = 10

# Candidates pulled from each leg before fusion. A larger pool than the final limit lets
# fusion reward notes that rank moderately in *both* legs over a one-leg spike.
DEFAULT_PER_CHANNEL_LIMIT = 20

# Max characters of a result snippet (preview text), trimmed on a word boundary.
_SNIPPET_MAX_CHARS = 280


def reciprocal_rank_fusion(
    ranked_keys_per_channel: Sequence[Sequence[str]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Fuse several ranked lists of keys into one RRF score per key.

    Each inner sequence is one channel's results, **best first**. The fused score for a
    key is ``sum_channels( weight / (k + rank) )`` with ``rank`` 1-based. A key absent from
    a channel simply contributes nothing from that channel.

    Args:
        ranked_keys_per_channel: One ordered key list per channel (best first).
        k: RRF damping constant (must be >= 1).
        weights: Optional per-channel weights (defaults to 1.0 each). Length must match.

    Returns:
        Mapping ``key -> fused score`` (unordered; caller sorts). Empty if no input.

    Raises:
        ValueError: if ``k`` < 1 or ``weights`` length != number of channels.
    """
    if k < 1:
        raise ValueError("RRF k must be >= 1")
    if weights is not None and len(weights) != len(ranked_keys_per_channel):
        raise ValueError("weights length must match the number of channels")

    scores: dict[str, float] = {}
    for channel_idx, keys in enumerate(ranked_keys_per_channel):
        weight = 1.0 if weights is None else weights[channel_idx]
        for rank, key in enumerate(keys, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return scores


def _make_snippet(text: str, *, max_chars: int = _SNIPPET_MAX_CHARS) -> str:
    """Collapse whitespace and trim ``text`` to a short preview on a word boundary."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[:max_chars].rsplit(" ", 1)[0].rstrip()
    return f"{cut}…"


def _best_chunk_per_note(dense_hits: Sequence[ScoredChunk]) -> list[ScoredChunk]:
    """Collapse chunk-level dense hits to one best hit per note, preserving rank order.

    ``VectorIndex.search`` returns chunks best-first; a note can match on several chunks.
    For note-level fusion we keep each note's first (highest-scoring) chunk and drop the
    rest, so a note's dense *rank* is the rank of its best chunk.
    """
    seen: set[str] = set()
    out: list[ScoredChunk] = []
    for hit in dense_hits:
        if hit.note_id in seen:
            continue
        seen.add(hit.note_id)
        out.append(hit)
    return out


def fuse_dense_and_keyword(
    dense_hits: Sequence[ScoredChunk],
    keyword_hits: Sequence[SearchResult],
    *,
    k: int = DEFAULT_RRF_K,
    limit: int = DEFAULT_LIMIT,
    dense_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[SearchResult]:
    """Fuse the dense (chunk-level) and keyword (note-level) legs into note-level results.

    Pure function (no I/O) so the fusion logic is unit-testable in isolation. Dense hits
    are collapsed to one-best-chunk-per-note first; both legs are then ranked and fused
    with :func:`reciprocal_rank_fusion`. Provenance prefers the dense chunk (it carries the
    heading breadcrumb and chunk id); the snippet prefers the dense chunk text. Results are
    sorted by fused score descending, ties broken by ``note_id`` for determinism.

    Args:
        dense_hits: Chunk-level hits from the vector index, best first.
        keyword_hits: Note-level hits from the BM25/FTS leg, best first.
        k: RRF damping constant.
        limit: Maximum number of fused results to return.
        dense_weight: RRF weight for the dense channel.
        keyword_weight: RRF weight for the keyword channel.

    Returns:
        Up to ``limit`` fused :class:`SearchResult`s with ``matched_channels`` recording
        which legs contributed.

    Raises:
        ValueError: if ``limit`` < 0 (via the underlying checks) or ``k`` < 1.
    """
    if limit < 0:
        raise ValueError("limit must be >= 0")

    dense_by_note = _best_chunk_per_note(dense_hits)
    dense_order = [hit.note_id for hit in dense_by_note]
    keyword_order = [hit.note_id for hit in keyword_hits]

    fused_scores = reciprocal_rank_fusion(
        [dense_order, keyword_order], k=k, weights=[dense_weight, keyword_weight]
    )

    dense_index = {hit.note_id: hit for hit in dense_by_note}
    keyword_index = {hit.note_id: hit for hit in keyword_hits}

    results: list[SearchResult] = []
    for note_id, score in fused_scores.items():
        dense_hit = dense_index.get(note_id)
        keyword_hit = keyword_index.get(note_id)

        channels: list[RetrievalChannel] = []
        if dense_hit is not None:
            channels.append(RetrievalChannel.dense)
        if keyword_hit is not None:
            channels.append(RetrievalChannel.keyword)

        # Prefer the dense chunk's provenance/snippet (richer: heading breadcrumb + chunk
        # id); fall back to the keyword result when the note only matched lexically.
        if dense_hit is not None:
            provenance: Provenance = dense_hit.provenance
            snippet = _make_snippet(dense_hit.text)
        else:
            assert keyword_hit is not None  # a fused note matched at least one channel
            provenance = keyword_hit.provenance
            snippet = _make_snippet(keyword_hit.snippet)

        results.append(
            SearchResult(
                note_id=note_id,
                score=score,
                provenance=provenance,
                snippet=snippet,
                matched_channels=channels,
            )
        )

    results.sort(key=lambda r: (-r.score, r.note_id))
    return results[:limit]


class HybridRetriever:
    """Runs the dense + keyword legs against the injected stores and RRF-fuses them.

    Storage-agnostic by construction: it depends only on the abstract
    :class:`~terra.core.interfaces.VectorIndex` and
    :class:`~terra.core.interfaces.MetadataStore` plus an :class:`~terra.index.embedder.Embedder`,
    so the identical retriever serves both the embedded desktop build and the Postgres+Qdrant
    server build.
    """

    def __init__(
        self,
        vector_index: VectorIndex,
        metadata_store: MetadataStore,
        embedder: Embedder,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        dense_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if dense_weight < 0 or keyword_weight < 0:
            raise ValueError("channel weights must be >= 0")
        self._index = vector_index
        self._store = metadata_store
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._dense_weight = dense_weight
        self._keyword_weight = keyword_weight

    async def search(
        self,
        query: str,
        *,
        filters: RetrievalFilter | None = None,
        limit: int = DEFAULT_LIMIT,
        per_channel_limit: int = DEFAULT_PER_CHANNEL_LIMIT,
    ) -> list[SearchResult]:
        """Hybrid-search the corpus within the metadata pre-filter scope.

        Args:
            query: The natural-language query. Must be non-empty.
            filters: Metadata pre-filter (case/project/chat/tags/type/date) applied in
                both tiers before fusion. ``None`` searches the whole corpus.
            limit: Maximum fused results to return.
            per_channel_limit: Candidates pulled from each leg before fusion.

        Returns:
            Fused, provenance-bearing results, best first.

        Raises:
            ValueError: if ``query`` is blank, ``limit``/``per_channel_limit`` < 1, or the
                embedder dimensionality does not match the vector index.
        """
        if not query.strip():
            raise ValueError("query must be non-empty")
        if limit < 1 or per_channel_limit < 1:
            raise ValueError("limit and per_channel_limit must be >= 1")
        if self._embedder.dim != self._index.embedding_dim:
            raise ValueError(
                f"embedder dim {self._embedder.dim} != index dim {self._index.embedding_dim}; "
                "the index must be rebuilt for the active embedder"
            )

        # Resolve the metadata pre-filter to an allowlist of note ids in the relational tier
        # (authoritative for scope — Option A). The dense leg then restricts KNN to this
        # allowlist; an unscoped query (filters is None) searches the whole index.
        allowed_note_ids = await self._resolve_scope(filters)

        dense_hits = await self._dense_search(
            query, filters=filters, note_ids=allowed_note_ids, limit=per_channel_limit
        )

        # Lexical leg: BM25/FTS, with the same filter applied relationally.
        keyword_hits = await self._store.keyword_search(
            query, filters=filters, limit=per_channel_limit
        )

        fused = fuse_dense_and_keyword(
            dense_hits,
            keyword_hits,
            k=self._rrf_k,
            limit=limit,
            dense_weight=self._dense_weight,
            keyword_weight=self._keyword_weight,
        )
        return await self._enrich_provenance(fused)

    async def _enrich_provenance(self, results: list[SearchResult]) -> list[SearchResult]:
        """Fill ``file_path`` + ``git_rev`` on each result's provenance from the ledger.

        The vector index cannot supply these — ``upsert_note_chunks`` only receives the
        note id and chunks, and storing the file path/commit in the index would drift on
        every git commit. The **consistency ledger is authoritative** for a note's location
        and indexed git revision, so we look each up here. Results are already note-level
        (one per note), so this is exactly **one ledger read per distinct note**, not per
        chunk. Without it, ``Provenance.file_path`` would be a placeholder and the
        Definition-of-Done requirement that every result carry file path + git rev breaks.

        A note missing a ledger entry (should not happen for an indexed note) keeps its
        existing provenance rather than failing the whole query.
        """
        cache: dict[str, LedgerEntry | None] = {}
        enriched: list[SearchResult] = []
        for result in results:
            note_id = result.note_id
            if note_id not in cache:
                cache[note_id] = await self._store.get_ledger_entry(note_id)
            entry = cache[note_id]
            if entry is None:
                enriched.append(result)
                continue
            provenance = result.provenance.model_copy(
                update={
                    "file_path": entry.location.relpath,
                    "git_rev": entry.git_rev,
                }
            )
            enriched.append(result.model_copy(update={"provenance": provenance}))
        return enriched

    async def _resolve_scope(self, filters: RetrievalFilter | None) -> list[str] | None:
        """Resolve a metadata filter into the allowlist of note ids the dense leg may rank.

        Returns ``None`` for an unscoped query (search the whole index). For a scoped query
        returns the (possibly empty) list of note ids in scope, read from the consistency
        ledger — the relational tier is the single, authoritative source of scope.
        """
        if filters is None:
            return None
        entries = await self._store.list_ledger_entries(scope=filters)
        return [entry.note_id for entry in entries]

    async def _dense_search(
        self,
        query: str,
        *,
        filters: RetrievalFilter | None,
        note_ids: list[str] | None,
        limit: int,
    ) -> Sequence[ScoredChunk]:
        """Embed the query and run the dense leg, honouring the resolved scope allowlist."""
        # A scoped query whose scope is empty has no dense candidates; skip the ANN call.
        if note_ids is not None and not note_ids:
            return []
        query_vector = self._embedder.embed_query(query)
        return await self._index.search(
            query_vector, note_ids=note_ids, filters=filters, limit=limit
        )
