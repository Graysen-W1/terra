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
