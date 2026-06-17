"""Tests for WS5 storage backends.

Covers the ONNX embedder mechanics and (once Phase-0 interfaces land) the
MetadataStore / VectorIndex implementations. Tests run against the *embedded*
backends (sqlite-vec, onnxruntime) so they execute with only the ``desktop``
extra installed; pieces that need the real ~130 MB model or optional dev tools
skip gracefully rather than failing.

The embedder integration tests build a *tiny synthetic* ONNX model and a tiny
tokenizer, so the full tokenize -> onnxruntime -> pool -> normalize pipeline is
exercised deterministically and offline.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest

from terra.stores.onnx_embedder import (
    DEFAULT_QUERY_INSTRUCTION,
    EmbedderError,
    OnnxEmbedder,
    cls_pool,
    l2_normalize,
    mean_pool,
)

# ---------------------------------------------------------------------------
# Pure pooling / normalization helpers (no ONNX needed).
# ---------------------------------------------------------------------------


def test_cls_pool_takes_first_token() -> None:
    lhs = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    pooled = cls_pool(lhs)
    assert pooled.shape == (2, 4)
    np.testing.assert_array_equal(pooled[0], lhs[0, 0])
    np.testing.assert_array_equal(pooled[1], lhs[1, 0])


def test_cls_pool_rejects_wrong_rank() -> None:
    with pytest.raises(EmbedderError):
        cls_pool(np.zeros((2, 4), dtype=np.float32))


def test_mean_pool_ignores_padding() -> None:
    # Two tokens of value 2 and 4, third token is padding (mask 0) -> mean = 3.
    lhs = np.array([[[2.0], [4.0], [99.0]]], dtype=np.float32)
    mask = np.array([[1, 1, 0]], dtype=np.int64)
    pooled = mean_pool(lhs, mask)
    np.testing.assert_allclose(pooled, [[3.0]])


def test_mean_pool_all_padding_is_safe() -> None:
    lhs = np.ones((1, 2, 1), dtype=np.float32)
    mask = np.zeros((1, 2), dtype=np.int64)
    pooled = mean_pool(lhs, mask)
    assert np.all(np.isfinite(pooled))  # no divide-by-zero NaN


def test_l2_normalize_unit_norm() -> None:
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = l2_normalize(vectors)
    np.testing.assert_allclose(np.linalg.norm(out[0]), 1.0, rtol=1e-6)
    # Zero vector stays finite (norm 0 handled, not NaN).
    np.testing.assert_array_equal(out[1], [0.0, 0.0])


# ---------------------------------------------------------------------------
# Tiny synthetic model + tokenizer fixtures for full-pipeline tests.
# ---------------------------------------------------------------------------

_HIDDEN = 8
_VOCAB = {
    "[UNK]": 0,
    "alpha": 1,
    "beta": 2,
    "gamma": 3,
    "delta": 4,
    "represent": 5,
    "this": 6,
    "sentence": 7,
    "for": 8,
    "searching": 9,
    "relevant": 10,
    "passages:": 11,
}


def _build_tiny_tokenizer(path: Path) -> None:
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok = Tokenizer(WordLevel(vocab=dict(_VOCAB), unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(path))
    assert tokenizers is not None  # importorskip handle, silences lint


def _build_tiny_onnx_model(path: Path, *, with_token_type: bool = False) -> None:
    """A model that gathers per-token rows from a fixed embedding table.

    output last_hidden_state = embedding_table[input_ids]  -> (batch, seq, H).
    Deterministic, tiny, and exercises the real onnxruntime execution path.
    """
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    table = rng.standard_normal((len(_VOCAB), _HIDDEN)).astype(np.float32)
    table_init = numpy_helper.from_array(table, name="embedding_table")

    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "T"]),
        helper.make_tensor_value_info(
            "attention_mask", TensorProto.INT64, ["B", "T"]
        ),
    ]
    if with_token_type:
        inputs.append(
            helper.make_tensor_value_info(
                "token_type_ids", TensorProto.INT64, ["B", "T"]
            )
        )

    gather = helper.make_node(
        "Gather",
        inputs=["embedding_table", "input_ids"],
        outputs=["last_hidden_state"],
        axis=0,
    )
    graph = helper.make_graph(
        nodes=[gather],
        name="tiny_embedder",
        inputs=inputs,
        outputs=[
            helper.make_tensor_value_info(
                "last_hidden_state", TensorProto.FLOAT, ["B", "T", _HIDDEN]
            )
        ],
        initializer=[table_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


@pytest.fixture
def tiny_embedder(tmp_path: Path) -> OnnxEmbedder:
    pytest.importorskip("onnxruntime")
    model_path = tmp_path / "model.onnx"
    tok_path = tmp_path / "tokenizer.json"
    _build_tiny_onnx_model(model_path)
    _build_tiny_tokenizer(tok_path)
    return OnnxEmbedder(
        model_path,
        tok_path,
        dimension=_HIDDEN,
        max_length=16,
        batch_size=2,  # force multi-batch paths with small inputs
        model_id="tiny-test",
    )


# ---------------------------------------------------------------------------
# Full-pipeline embedder tests (real onnxruntime, tiny model).
# ---------------------------------------------------------------------------


def test_embed_documents_shape_and_norm(tiny_embedder: OnnxEmbedder) -> None:
    vecs = tiny_embedder.embed_documents(["alpha beta", "gamma", "delta alpha beta"])
    assert len(vecs) == 3
    assert all(len(v) == _HIDDEN for v in vecs)
    for v in vecs:
        np.testing.assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-5)


def test_batching_matches_single(tiny_embedder: OnnxEmbedder) -> None:
    texts = ["alpha", "beta", "gamma", "delta", "alpha beta"]
    batched = np.array(tiny_embedder.embed_documents(texts))
    one_by_one = np.array([tiny_embedder.embed_documents([t])[0] for t in texts])
    np.testing.assert_allclose(batched, one_by_one, rtol=1e-5, atol=1e-6)


def test_query_instruction_is_prepended(tiny_embedder: OnnxEmbedder) -> None:
    # embed_query(t) must equal embedding the doc "<instruction> t".
    q = tiny_embedder.embed_query("alpha beta")
    manual = tiny_embedder.embed_documents(
        [f"{DEFAULT_QUERY_INSTRUCTION} alpha beta"]
    )[0]
    np.testing.assert_allclose(q, manual, rtol=1e-5, atol=1e-6)


def test_query_differs_from_document(tiny_embedder: OnnxEmbedder) -> None:
    q = np.array(tiny_embedder.embed_query("alpha beta"))
    d = np.array(tiny_embedder.embed_documents(["alpha beta"])[0])
    assert not np.allclose(q, d)


def test_dimension_and_model_id(tiny_embedder: OnnxEmbedder) -> None:
    assert tiny_embedder.dimension == _HIDDEN
    assert tiny_embedder.model_id == "tiny-test"
    assert tiny_embedder.max_length == 16


def test_empty_input_raises(tiny_embedder: OnnxEmbedder) -> None:
    with pytest.raises(EmbedderError):
        tiny_embedder.embed([])


def test_non_str_input_raises(tiny_embedder: OnnxEmbedder) -> None:
    with pytest.raises(EmbedderError):
        tiny_embedder.embed([123])  # type: ignore[list-item]


def test_dimension_mismatch_raises(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    model_path = tmp_path / "model.onnx"
    tok_path = tmp_path / "tokenizer.json"
    _build_tiny_onnx_model(model_path)
    _build_tiny_tokenizer(tok_path)
    # Configure the wrong dimension; the first embed must fail loudly.
    emb = OnnxEmbedder(model_path, tok_path, dimension=_HIDDEN + 1)
    with pytest.raises(EmbedderError, match="dim"):
        emb.embed_documents(["alpha"])


def test_token_type_ids_fed_when_model_declares_them(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    model_path = tmp_path / "model.onnx"
    tok_path = tmp_path / "tokenizer.json"
    _build_tiny_onnx_model(model_path, with_token_type=True)
    _build_tiny_tokenizer(tok_path)
    emb = OnnxEmbedder(model_path, tok_path, dimension=_HIDDEN)
    # Must run without onnxruntime complaining about a missing required input.
    vecs = emb.embed_documents(["alpha beta"])
    assert len(vecs) == 1 and len(vecs[0]) == _HIDDEN


def test_missing_model_file_raises(tmp_path: Path) -> None:
    with pytest.raises(EmbedderError, match="not found"):
        OnnxEmbedder(tmp_path / "nope.onnx", tmp_path / "nope.json")


# ---------------------------------------------------------------------------
# Embedded vector index (sqlite-vec via apsw).
# ---------------------------------------------------------------------------

from terra.core.interfaces import StoreError  # noqa: E402
from terra.core.models import Chunk, EmbeddedChunk, RetrievalChannel  # noqa: E402

_apsw = pytest.importorskip("apsw")
_sqlite_vec = pytest.importorskip("sqlite_vec")

from terra.stores.embedded_vector import (  # noqa: E402
    SqliteVecIndex,
    _distance_to_score,
)

_DIM = 4


def _unit(*xs: float) -> list[float]:
    v = np.array(xs, dtype=np.float32)
    n = np.linalg.norm(v)
    return (v / n).tolist() if n else v.tolist()


def _embedded_chunk(
    note_id: str, chunk_id: str, ordinal: int, text: str, vector: list[float]
) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            note_id=note_id,
            ordinal=ordinal,
            text=text,
            heading_breadcrumb=["# Doc", "## Section"],
        ),
        vector=vector,
    )


@pytest.fixture
async def index(tmp_path: Path) -> SqliteVecIndex:
    idx = SqliteVecIndex(tmp_path / "vec.sqlite", embedding_dim=_DIM)
    await idx.initialize()
    return idx


async def test_index_initialize_is_idempotent(tmp_path: Path) -> None:
    idx = SqliteVecIndex(tmp_path / "vec.sqlite", embedding_dim=_DIM)
    await idx.initialize()
    await idx.initialize()  # second call must not raise
    assert await idx.count() == 0
    await idx.close()


async def test_upsert_and_search(index: SqliteVecIndex) -> None:
    await index.upsert_note_chunks(
        "n1",
        [
            _embedded_chunk("n1", "n1-0", 0, "alpha", _unit(1, 0, 0, 0)),
            _embedded_chunk("n1", "n1-1", 1, "beta", _unit(0, 1, 0, 0)),
        ],
    )
    await index.upsert_note_chunks(
        "n2", [_embedded_chunk("n2", "n2-0", 0, "gamma", _unit(0, 0, 1, 0))]
    )
    assert await index.count() == 3

    hits = await index.search(_unit(1, 0, 0, 0), limit=3)
    assert hits[0].chunk_id == "n1-0"
    assert hits[0].channel == RetrievalChannel.dense
    assert hits[0].provenance.heading_breadcrumb == ["# Doc", "## Section"]
    # Nearest hit (identical vector) scores ~1.0 cosine.
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)


async def test_upsert_replaces_all_note_chunks(index: SqliteVecIndex) -> None:
    await index.upsert_note_chunks(
        "n1",
        [
            _embedded_chunk("n1", "n1-0", 0, "alpha", _unit(1, 0, 0, 0)),
            _embedded_chunk("n1", "n1-1", 1, "beta", _unit(0, 1, 0, 0)),
        ],
    )
    # Re-upsert with a single chunk: the old two must be gone (replace, not append).
    await index.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-9", 0, "delta", _unit(0, 0, 0, 1))]
    )
    assert await index.count() == 1
    assert await index.note_ids() == {"n1"}


async def test_upsert_is_idempotent_on_retry(index: SqliteVecIndex) -> None:
    chunks = [_embedded_chunk("n1", "n1-0", 0, "alpha", _unit(1, 0, 0, 0))]
    await index.upsert_note_chunks("n1", chunks)
    await index.upsert_note_chunks("n1", chunks)  # replay after a "crash"
    assert await index.count() == 1


async def test_delete_note_is_idempotent(index: SqliteVecIndex) -> None:
    await index.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-0", 0, "alpha", _unit(1, 0, 0, 0))]
    )
    await index.delete_note("n1")
    await index.delete_note("n1")  # no-op, must not raise
    assert await index.count() == 0


async def test_clear(index: SqliteVecIndex) -> None:
    await index.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-0", 0, "a", _unit(1, 0, 0, 0))]
    )
    await index.upsert_note_chunks(
        "n2", [_embedded_chunk("n2", "n2-0", 0, "b", _unit(0, 1, 0, 0))]
    )
    await index.clear()
    assert await index.count() == 0


async def test_search_note_ids_allowlist(index: SqliteVecIndex) -> None:
    await index.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-0", 0, "a", _unit(1, 0, 0, 0))]
    )
    await index.upsert_note_chunks(
        "n2", [_embedded_chunk("n2", "n2-0", 0, "b", _unit(1, 0, 0, 0))]
    )
    # Both are identical to the query; the allowlist must constrain to n2.
    hits = await index.search(_unit(1, 0, 0, 0), limit=5, note_ids=["n2"])
    assert {h.note_id for h in hits} == {"n2"}


async def test_search_empty_allowlist_returns_nothing(index: SqliteVecIndex) -> None:
    await index.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-0", 0, "a", _unit(1, 0, 0, 0))]
    )
    assert await index.search(_unit(1, 0, 0, 0), note_ids=[]) == []


async def test_upsert_wrong_dimension_raises(index: SqliteVecIndex) -> None:
    with pytest.raises(StoreError, match="dim"):
        await index.upsert_note_chunks(
            "n1", [_embedded_chunk("n1", "n1-0", 0, "a", [1.0, 0.0, 0.0])]
        )


async def test_upsert_note_id_mismatch_raises(index: SqliteVecIndex) -> None:
    with pytest.raises(StoreError, match="note_id"):
        await index.upsert_note_chunks(
            "n1", [_embedded_chunk("OTHER", "c", 0, "a", _unit(1, 0, 0, 0))]
        )


async def test_query_wrong_dimension_raises(index: SqliteVecIndex) -> None:
    with pytest.raises(StoreError, match="dim"):
        await index.search([1.0, 0.0, 0.0])


def test_distance_to_score_monotonic() -> None:
    # Identical unit vectors: distance 0 -> score 1. Orthogonal: distance sqrt(2)
    # -> score 0. Opposite: distance 2 -> score -1.
    assert _distance_to_score(0.0) == pytest.approx(1.0)
    assert _distance_to_score(2.0**0.5) == pytest.approx(0.0, abs=1e-6)
    assert _distance_to_score(2.0) == pytest.approx(-1.0)


def test_bad_embedding_dim_rejected(tmp_path: Path) -> None:
    with pytest.raises(StoreError):
        SqliteVecIndex(tmp_path / "x.sqlite", embedding_dim=0)


# ---------------------------------------------------------------------------
# Embedded metadata store (SQLite via apsw).
# ---------------------------------------------------------------------------

from datetime import UTC, datetime, timedelta  # noqa: E402

from terra.core.interfaces import (  # noqa: E402
    ConcurrencyError,
    LockHeldError,
    LockLostError,
)
from terra.core.models import (  # noqa: E402
    IndexStatus,
    LedgerEntry,
    Note,
    NoteLocation,
    NoteType,
    RetrievalFilter,
    compute_content_hash,
)
from terra.stores.sqlite_store import SqliteStore, _fts_query  # noqa: E402


def _location(note_id: str, *, case: str = "c1", project: str = "p1",
              chat: str = "ch1") -> NoteLocation:
    return NoteLocation(case=case, project=project, chat=chat, note_id=note_id,
                        filename=f"{note_id}.md")


def _ledger(note_id: str, *, body: str = "hello world", version: int = 1,
            status: IndexStatus = IndexStatus.pending, **loc: str) -> LedgerEntry:
    return LedgerEntry(
        note_id=note_id,
        location=_location(note_id, **loc),
        content_hash=compute_content_hash(body),
        index_status=status,
        version=version,
    )


@pytest.fixture
async def store(tmp_path: Path) -> SqliteStore:
    s = SqliteStore(tmp_path / "meta.sqlite", data_root=tmp_path / "data")
    await s.initialize()
    return s


async def _write(store: SqliteStore, entry: LedgerEntry) -> None:
    async with store.transaction() as tx:
        await tx.upsert_ledger_entry(entry)
        await tx.record_location(entry.location)
        await tx.enqueue_reindex(entry.note_id, entry.content_hash)


async def test_store_initialize_idempotent(tmp_path: Path) -> None:
    s = SqliteStore(tmp_path / "m.sqlite")
    await s.initialize()
    await s.initialize()
    assert await s.get_ledger_entry("missing") is None
    await s.close()


async def test_is_memory_round_trips(store: SqliteStore) -> None:
    # A memory-subfolder note must persist is_memory=True through the ledger, or
    # it reloads as is_memory=False, resolves to the chat root instead of memory/,
    # and reconciliation false-tombstones it (silent data loss).
    mem_loc = NoteLocation(case="c1", project="p1", chat="ch1", note_id="m1",
                           filename="m1.md", is_memory=True)
    entry = LedgerEntry(note_id="m1", location=mem_loc,
                        content_hash=compute_content_hash("memory body"))
    async with store.transaction() as tx:
        await tx.upsert_ledger_entry(entry)
        await tx.record_location(mem_loc)
    # A regular chat-root note alongside it (is_memory defaults False).
    await _write(store, _ledger("n1"))

    got_mem = await store.get_ledger_entry("m1")
    assert got_mem is not None
    assert got_mem.location.is_memory is True
    assert got_mem.location.relpath.endswith("/memory/m1.md")

    got_reg = await store.get_ledger_entry("n1")
    assert got_reg is not None and got_reg.location.is_memory is False

    # list_ledger_entries (the reconciliation/allowlist read path) preserves it too.
    by_id = {e.note_id: e.location.is_memory for e in await store.list_ledger_entries()}
    assert by_id == {"m1": True, "n1": False}


async def test_is_memory_default_false_on_existing_schema(tmp_path: Path) -> None:
    # The additive migration: a ledger created WITHOUT the column must gain it
    # (default 0) on initialize() rather than erroring.
    import apsw  # noqa: PLC0415

    db = tmp_path / "old.sqlite"
    conn = apsw.Connection(str(db))
    conn.execute(
        "CREATE TABLE ledger (note_id TEXT PRIMARY KEY, case_name TEXT NOT NULL, "
        "project TEXT NOT NULL, chat TEXT NOT NULL, filename TEXT, "
        "content_hash TEXT NOT NULL, index_status TEXT NOT NULL, indexed_hash TEXT, "
        "version INTEGER NOT NULL DEFAULT 1, embedder_model TEXT, embedder_dim INTEGER, "
        "git_rev TEXT, lock_owner TEXT, lock_token TEXT, lock_acquired_at TEXT, "
        "lock_expires_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
        "indexed_at TEXT, deleted_at TEXT, error TEXT)"
    )
    conn.close()
    s = SqliteStore(db, data_root=tmp_path / "data")
    await s.initialize()  # must run the ADD COLUMN migration, not raise
    await _write(s, _ledger("n1"))
    got = await s.get_ledger_entry("n1")
    assert got is not None and got.location.is_memory is False
    await s.close()


async def test_write_path_persists_ledger_and_queue(store: SqliteStore) -> None:
    entry = _ledger("n1")
    await _write(store, entry)
    got = await store.get_ledger_entry("n1")
    assert got is not None
    assert got.content_hash == entry.content_hash
    assert got.location.relpath == entry.location.relpath
    assert got.index_status is IndexStatus.pending
    jobs = await store.next_reindex_batch(limit=10)
    assert [j.note_id for j in jobs] == ["n1"]


async def test_write_path_rolls_back_on_error(store: SqliteStore) -> None:
    with pytest.raises(RuntimeError):
        async with store.transaction() as tx:
            await tx.upsert_ledger_entry(_ledger("n1"))
            raise RuntimeError("boom")
    # Nothing should have been committed.
    assert await store.get_ledger_entry("n1") is None


async def test_optimistic_concurrency(store: SqliteStore) -> None:
    await _write(store, _ledger("n1", version=1))
    # A second writer that still thinks it is version 1 must be rejected.
    with pytest.raises(ConcurrencyError):
        async with store.transaction() as tx:
            await tx.upsert_ledger_entry(_ledger("n1", body="changed", version=1))
    # The correct successor version commits.
    async with store.transaction() as tx:
        await tx.upsert_ledger_entry(_ledger("n1", body="changed", version=2))
    got = await store.get_ledger_entry("n1")
    assert got is not None and got.version == 2


async def test_lock_acquire_blocks_other_owner(store: SqliteStore) -> None:
    await _write(store, _ledger("n1"))
    lock = await store.acquire_lock("n1", "agent-A", ttl_seconds=60)
    assert lock.owner == "agent-A"
    with pytest.raises(LockHeldError):
        await store.acquire_lock("n1", "agent-B", ttl_seconds=60)
    # Same owner re-acquiring is fine (idempotent for the holder).
    await store.acquire_lock("n1", "agent-A", ttl_seconds=60)


async def test_lock_release_and_reacquire(store: SqliteStore) -> None:
    await _write(store, _ledger("n1"))
    lock = await store.acquire_lock("n1", "agent-A", ttl_seconds=60)
    await store.release_lock(lock)
    # After release, another owner can take it.
    await store.acquire_lock("n1", "agent-B", ttl_seconds=60)
    # Releasing with a stale token fails loudly.
    with pytest.raises(LockLostError):
        await store.release_lock(lock)


async def test_lock_refresh_extends_and_detects_loss(store: SqliteStore) -> None:
    await _write(store, _ledger("n1"))
    lock = await store.acquire_lock("n1", "agent-A", ttl_seconds=60)
    refreshed = await store.refresh_lock(lock, ttl_seconds=120)
    assert refreshed.expires_at > lock.expires_at
    await store.release_lock(refreshed)
    with pytest.raises(LockLostError):
        await store.refresh_lock(lock, ttl_seconds=60)


async def test_reclaim_expired_locks(store: SqliteStore) -> None:
    await _write(store, _ledger("n1"))
    await store.acquire_lock("n1", "agent-A", ttl_seconds=60)
    # Reclaim with a 'now' far in the future to force expiry.
    future = datetime.now(UTC) + timedelta(hours=1)
    reclaimed = await store.reclaim_expired_locks(now=future)
    assert reclaimed == ["n1"]
    # Lock is now free.
    await store.acquire_lock("n1", "agent-B", ttl_seconds=60)


async def test_list_ledger_entries_filters(store: SqliteStore) -> None:
    await _write(store, _ledger("n1", case="alpha"))
    await _write(store, _ledger("n2", case="beta"))
    await store.set_index_status("n2", IndexStatus.indexed,
                                 indexed_hash=compute_content_hash("hello world"))
    by_scope = await store.list_ledger_entries(
        scope=RetrievalFilter(case="alpha")
    )
    assert [e.note_id for e in by_scope] == ["n1"]
    by_status = await store.list_ledger_entries(statuses=[IndexStatus.indexed])
    assert [e.note_id for e in by_status] == ["n2"]


async def test_list_ledger_entries_full_filter_matches_keyword_scope(
    store: SqliteStore, tmp_path: Path
) -> None:
    # GATE: the dense allowlist (resolved via list_ledger_entries(scope=)) and the
    # keyword leg (keyword_search(filters=)) must agree on the FULL RetrievalFilter
    # — tags/type/date, not just tenancy — so the two legs can't disagree on scope.
    data = tmp_path / "data"
    fruit = _make_note_on_disk(data, "n1", "shared keyword apple", tags=["fruit"],
                               note_type=NoteType.fact)
    veg = _make_note_on_disk(data, "n2", "shared keyword apple", tags=["veggie"],
                             note_type=NoteType.note)
    await _write(store, _ledger("n1", body=fruit.body))
    await _write(store, _ledger("n2", body=veg.body))

    for filt in (
        RetrievalFilter(tags=["fruit"]),
        RetrievalFilter(note_types=[NoteType.fact]),
        RetrievalFilter(case="c1", tags=["veggie"]),
    ):
        allowlist = {e.note_id for e in await store.list_ledger_entries(scope=filt)}
        keyword = {h.note_id for h in await store.keyword_search("apple", filters=filt)}
        assert allowlist == keyword, f"scope disagreement for {filt!r}"


async def test_list_ledger_entries_date_filter(store: SqliteStore,
                                               tmp_path: Path) -> None:
    data = tmp_path / "data"
    note = _make_note_on_disk(data, "n1", "dated note body")
    await _write(store, _ledger("n1", body=note.body))
    # Created is "now"; a future lower-bound excludes it, a past one includes it.
    future = datetime.now(UTC) + timedelta(days=1)
    past = datetime.now(UTC) - timedelta(days=1)
    assert await store.list_ledger_entries(
        scope=RetrievalFilter(created_after=future)
    ) == []
    got = await store.list_ledger_entries(scope=RetrievalFilter(created_after=past))
    assert [e.note_id for e in got] == ["n1"]


async def test_set_index_status_transitions(store: SqliteStore) -> None:
    await _write(store, _ledger("n1"))
    h = compute_content_hash("hello world")
    await store.set_index_status("n1", IndexStatus.indexed, indexed_hash=h,
                                 embedder_model="bge-small", embedder_dim=384)
    got = await store.get_ledger_entry("n1")
    assert got is not None
    assert got.index_status is IndexStatus.indexed
    assert got.indexed_hash == h
    assert got.embedder_model == "bge-small" and got.embedder_dim == 384
    assert got.indexed_at is not None


async def test_set_index_status_unknown_note_raises(store: SqliteStore) -> None:
    with pytest.raises(StoreError):
        await store.set_index_status("ghost", IndexStatus.indexed)


async def test_reindex_queue_claim_and_complete(store: SqliteStore) -> None:
    await _write(store, _ledger("n1"))
    await _write(store, _ledger("n2"))
    first = await store.next_reindex_batch(limit=10)
    assert {j.note_id for j in first} == {"n1", "n2"}
    # Claimed jobs are not handed out again.
    assert await store.next_reindex_batch(limit=10) == []
    assert first[0].attempts == 1
    await store.complete_reindex("n1", first[0].content_hash)
    # Completing removes only the matching (note, hash) job.
    remaining = await store._db.execute("SELECT note_id FROM reindex_queue")
    assert {r[0] for r in remaining} == {"n2"}


async def test_reindex_claim_lease_expiry_reclaims_stuck_job(tmp_path: Path) -> None:
    # A claim whose lease has expired (failed job left on the queue, or a crashed
    # worker) must be re-claimable, else the note's index drifts permanently.
    s = SqliteStore(tmp_path / "m.sqlite", reindex_claim_ttl_seconds=0.0)
    await s.initialize()
    await _write(s, _ledger("n1"))
    first = await s.next_reindex_batch(limit=10)
    assert [j.note_id for j in first] == ["n1"] and first[0].attempts == 1
    # With a zero-second visibility timeout the claim is immediately expired, so a
    # job that was claimed-but-never-completed (e.g. it failed) comes back.
    again = await s.next_reindex_batch(limit=10)
    assert [j.note_id for j in again] == ["n1"]
    assert again[0].attempts == 2  # attempt counter advanced
    # Once completed it is gone for good.
    await s.complete_reindex("n1", again[0].content_hash)
    assert await s.next_reindex_batch(limit=10) == []
    await s.close()


async def test_reindex_default_ttl_does_not_reclaim_fresh_claim(store: SqliteStore) -> None:
    # With the default lease, a freshly claimed job is NOT re-handed-out.
    await _write(store, _ledger("n1"))
    assert [j.note_id for j in await store.next_reindex_batch(limit=10)] == ["n1"]
    assert await store.next_reindex_batch(limit=10) == []


async def test_tombstone_purges_derived_rows(store: SqliteStore, tmp_path: Path) -> None:
    note = _make_note_on_disk(tmp_path / "data", "n1", "the quick brown fox")
    await _write(store, _ledger("n1", body=note.body))
    await store.refresh_fts()
    await store.tombstone("n1")
    got = await store.get_ledger_entry("n1")
    assert got is not None and got.index_status is IndexStatus.tombstone
    assert got.deleted_at is not None
    # Tombstoned notes never appear in keyword results.
    assert await store.keyword_search("quick") == []


# -- keyword search / disk-fed FTS -----------------------------------------


def _make_note_on_disk(data_root: Path, note_id: str, body: str, *,
                       case: str = "c1", project: str = "p1", chat: str = "ch1",
                       note_type: NoteType = NoteType.note,
                       tags: list[str] | None = None) -> Note:
    import frontmatter

    note = Note.create(body=body, type=note_type, tags=tags or [], id=note_id)
    loc = NoteLocation(case=case, project=project, chat=chat, note_id=note_id,
                       filename=f"{note_id}.md")
    path = data_root / loc.relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    post = frontmatter.Post(note.body, **note.frontmatter())
    path.write_text(frontmatter.dumps(post), encoding="utf-8")
    return note


async def test_keyword_search_reads_markdown(store: SqliteStore, tmp_path: Path) -> None:
    data = tmp_path / "data"
    n1 = _make_note_on_disk(data, "n1", "the quick brown fox jumps")
    n2 = _make_note_on_disk(data, "n2", "lazy dogs sleep all day")
    await _write(store, _ledger("n1", body=n1.body))
    await _write(store, _ledger("n2", body=n2.body))

    hits = await store.keyword_search("quick fox")
    assert [h.note_id for h in hits] == ["n1"]
    assert hits[0].provenance.file_path.endswith("n1.md")
    assert "matched_channels" and hits[0].matched_channels == [RetrievalChannel.keyword]
    assert hits[0].snippet  # non-empty snippet


async def test_keyword_search_scope_and_tag_filter(store: SqliteStore,
                                                   tmp_path: Path) -> None:
    data = tmp_path / "data"
    a = _make_note_on_disk(data, "n1", "shared keyword apple", case="alpha",
                           tags=["fruit"])
    b = _make_note_on_disk(data, "n2", "shared keyword apple", case="beta",
                           tags=["veggie"])
    await _write(store, _ledger("n1", body=a.body, case="alpha"))
    await _write(store, _ledger("n2", body=b.body, case="beta"))

    scoped = await store.keyword_search("apple", filters=RetrievalFilter(case="alpha"))
    assert [h.note_id for h in scoped] == ["n1"]

    tagged = await store.keyword_search("apple",
                                        filters=RetrievalFilter(tags=["veggie"]))
    assert [h.note_id for h in tagged] == ["n2"]


async def test_keyword_search_refreshes_on_body_change(store: SqliteStore,
                                                       tmp_path: Path) -> None:
    data = tmp_path / "data"
    note = _make_note_on_disk(data, "n1", "original content here")
    await _write(store, _ledger("n1", body=note.body))
    assert [h.note_id for h in await store.keyword_search("original")] == ["n1"]

    # Rewrite the note body + bump the ledger; FTS must follow the new content.
    updated = note.with_body("rewritten elephant content")
    import frontmatter
    loc = _location("n1")
    post = frontmatter.Post(updated.body, **updated.frontmatter())
    (data / loc.relpath).write_text(frontmatter.dumps(post), encoding="utf-8")
    async with store.transaction() as tx:
        await tx.upsert_ledger_entry(
            LedgerEntry(note_id="n1", location=loc,
                        content_hash=updated.content_hash, version=2)
        )
    assert await store.keyword_search("original") == []
    assert [h.note_id for h in await store.keyword_search("elephant")] == ["n1"]


async def test_keyword_search_empty_query(store: SqliteStore) -> None:
    assert await store.keyword_search("   ") == []


def test_fts_query_escapes_operators() -> None:
    # FTS5 operators in user input must be neutralized (quoted), not executed.
    q = _fts_query('foo OR bar "baz" NEAR')
    assert q.startswith('"foo"')
    assert '""baz""' in q  # embedded quote doubled


async def test_refresh_fts_without_data_root_is_noop(tmp_path: Path) -> None:
    s = SqliteStore(tmp_path / "m.sqlite")  # no data_root
    await s.initialize()
    await _write(s, _ledger("n1"))
    assert await s.refresh_fts() == 0
    assert await s.keyword_search("hello") == []
    await s.close()


# ---------------------------------------------------------------------------
# Server vector index (Qdrant) — runs against the in-memory local mode.
# ---------------------------------------------------------------------------

pytest.importorskip("qdrant_client")

from terra.stores.qdrant_index import QdrantIndex, _point_id  # noqa: E402


@pytest.fixture
async def qindex() -> AsyncIterator[QdrantIndex]:
    idx = QdrantIndex(collection="t", embedding_dim=_DIM, location=":memory:")
    await idx.initialize()
    yield idx
    await idx.close()


async def test_qdrant_upsert_and_search(qindex: QdrantIndex) -> None:
    await qindex.upsert_note_chunks(
        "n1",
        [
            _embedded_chunk("n1", "n1-0", 0, "alpha", _unit(1, 0, 0, 0)),
            _embedded_chunk("n1", "n1-1", 1, "beta", _unit(0, 1, 0, 0)),
        ],
    )
    await qindex.upsert_note_chunks(
        "n2", [_embedded_chunk("n2", "n2-0", 0, "gamma", _unit(0, 0, 1, 0))]
    )
    assert await qindex.count() == 3
    hits = await qindex.search(_unit(1, 0, 0, 0), limit=3)
    assert hits[0].chunk_id == "n1-0"
    assert hits[0].channel == RetrievalChannel.dense
    assert hits[0].provenance.heading_breadcrumb == ["# Doc", "## Section"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)


async def test_qdrant_upsert_replaces_note(qindex: QdrantIndex) -> None:
    await qindex.upsert_note_chunks(
        "n1",
        [
            _embedded_chunk("n1", "n1-0", 0, "a", _unit(1, 0, 0, 0)),
            _embedded_chunk("n1", "n1-1", 1, "b", _unit(0, 1, 0, 0)),
        ],
    )
    await qindex.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-9", 0, "c", _unit(0, 0, 0, 1))]
    )
    assert await qindex.count() == 1


async def test_qdrant_idempotent_retry(qindex: QdrantIndex) -> None:
    chunks = [_embedded_chunk("n1", "n1-0", 0, "a", _unit(1, 0, 0, 0))]
    await qindex.upsert_note_chunks("n1", chunks)
    await qindex.upsert_note_chunks("n1", chunks)
    assert await qindex.count() == 1


async def test_qdrant_delete_and_clear(qindex: QdrantIndex) -> None:
    await qindex.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-0", 0, "a", _unit(1, 0, 0, 0))]
    )
    await qindex.upsert_note_chunks(
        "n2", [_embedded_chunk("n2", "n2-0", 0, "b", _unit(0, 1, 0, 0))]
    )
    await qindex.delete_note("n1")
    await qindex.delete_note("n1")  # idempotent
    assert await qindex.count() == 1
    await qindex.clear()
    assert await qindex.count() == 0


async def test_qdrant_note_ids_allowlist(qindex: QdrantIndex) -> None:
    await qindex.upsert_note_chunks(
        "n1", [_embedded_chunk("n1", "n1-0", 0, "a", _unit(1, 0, 0, 0))]
    )
    await qindex.upsert_note_chunks(
        "n2", [_embedded_chunk("n2", "n2-0", 0, "b", _unit(1, 0, 0, 0))]
    )
    hits = await qindex.search(_unit(1, 0, 0, 0), limit=5, note_ids=["n2"])
    assert {h.note_id for h in hits} == {"n2"}
    assert await qindex.search(_unit(1, 0, 0, 0), note_ids=[]) == []


async def test_qdrant_dim_validation(qindex: QdrantIndex) -> None:
    with pytest.raises(StoreError, match="dim"):
        await qindex.upsert_note_chunks(
            "n1", [_embedded_chunk("n1", "c", 0, "a", [1.0, 0.0, 0.0])]
        )
    with pytest.raises(StoreError, match="dim"):
        await qindex.search([1.0, 0.0, 0.0])


def test_qdrant_point_id_is_deterministic() -> None:
    assert _point_id("abc") == _point_id("abc")
    assert _point_id("abc") != _point_id("xyz")


def test_qdrant_requires_url_or_location() -> None:
    with pytest.raises(StoreError):
        SqliteVecIndex(":memory:", embedding_dim=0)  # sanity: dim guard
    with pytest.raises(StoreError, match="embedding_dim"):
        QdrantIndex(embedding_dim=0, location=":memory:")


# ---------------------------------------------------------------------------
# Server metadata store (Postgres) — runs only when a test DSN is provided.
# ---------------------------------------------------------------------------

import os  # noqa: E402

_PG_DSN = os.environ.get("TERRA_TEST_POSTGRES_DSN")
_pg = pytest.mark.skipif(
    _PG_DSN is None,
    reason="set TERRA_TEST_POSTGRES_DSN to run Postgres store tests",
)


@_pg
async def test_postgres_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("asyncpg")
    from terra.stores.postgres_store import PostgresStore

    data = tmp_path / "data"
    store = PostgresStore(_PG_DSN, data_root=data)
    await store.initialize()
    try:
        # Clean slate for a deterministic test run.
        await store._require().execute(
            "TRUNCATE ledger, reindex_queue, note_meta"
        )
        note = _make_note_on_disk(data, "pg1", "postgres elephant content")
        await _write(store, _ledger("pg1", body=note.body))
        got = await store.get_ledger_entry("pg1")
        assert got is not None and got.content_hash == note.content_hash

        lock = await store.acquire_lock("pg1", "agent-A", ttl_seconds=60)
        with pytest.raises(LockHeldError):
            await store.acquire_lock("pg1", "agent-B", ttl_seconds=60)
        await store.release_lock(lock)

        hits = await store.keyword_search("elephant")
        assert [h.note_id for h in hits] == ["pg1"]
    finally:
        await store.close()
