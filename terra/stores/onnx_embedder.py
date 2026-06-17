"""ONNX text embedder for Terra (WS5 — storage backends).

Runs a sentence-embedding transformer — by default ``BAAI/bge-small-en-v1.5``
(384-dim) — through `onnxruntime`, with tokenization handled by the HuggingFace
`tokenizers` library. Deliberately **no torch**: the same lean ONNX embedder is
bundled in both the desktop (.dmg) and server distributions, so a note embedded
on the desktop and the same note embedded on the server land at the *same point*
in vector space (index parity across distributions).

The embedder is intentionally decoupled from the relational/vector stores. It is
consumed by WS3 (index & retrieval) through Phase-0's embedder/`VectorIndex`
interface; this module only provides the concrete ONNX mechanics behind that
interface. The public surface (`embed_documents`, `embed_query`, `dimension`)
is the universal embedder contract so it structurally satisfies that interface
without importing core.

BGE pooling/normalization follows the model authors' guidance (FlagEmbedding):
take the ``[CLS]`` token's last hidden state, then L2-normalize. For retrieval,
a short instruction is prepended to *queries only* (not passages).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Defaults for the chosen embedder (decided by Scout 2 / Coordinator).
# ---------------------------------------------------------------------------

#: HuggingFace id of the default model. Same ONNX export is used server + desktop.
DEFAULT_MODEL_ID = "BAAI/bge-small-en-v1.5"
#: Output dimensionality of the default model.
DEFAULT_DIMENSION = 384
#: Token cap for the default model.
DEFAULT_MAX_LENGTH = 512
#: Instruction prepended to *queries* (not passages) for retrieval, per BGE docs.
DEFAULT_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages:"
#: Environment variable pointing at a directory holding ``model.onnx`` +
#: ``tokenizer.json`` for the embedder. Lets the desktop bundle / server image
#: ship the weights out-of-band (weights are gitignored — large & rebuildable).
MODEL_DIR_ENV = "TERRA_EMBEDDER_DIR"

PoolingMethod = Literal["cls", "mean"]


class EmbedderError(RuntimeError):
    """Raised when the embedder cannot be constructed or run.

    Used for all explicit failures (missing model files, malformed ONNX I/O,
    empty input) so callers can distinguish embedder problems from generic
    runtime errors. No silent failures.
    """


# ---------------------------------------------------------------------------
# Pure pooling / normalization helpers (no ONNX, fully unit-testable).
# ---------------------------------------------------------------------------


def cls_pool(last_hidden_state: NDArray[np.float32]) -> NDArray[np.float32]:
    """Return the ``[CLS]`` (first) token embedding for each sequence.

    ``last_hidden_state`` has shape ``(batch, seq_len, hidden)``; the result has
    shape ``(batch, hidden)``. This is the pooling BGE models are trained for.
    """
    if last_hidden_state.ndim != 3:
        raise EmbedderError(
            f"expected last_hidden_state of rank 3 (batch, seq, hidden), "
            f"got shape {last_hidden_state.shape}"
        )
    return np.ascontiguousarray(last_hidden_state[:, 0], dtype=np.float32)


def mean_pool(
    last_hidden_state: NDArray[np.float32], attention_mask: NDArray[np.int64]
) -> NDArray[np.float32]:
    """Attention-masked mean pooling over the sequence dimension.

    Tokens with a zero attention mask (padding) are excluded from the average.
    Provided for models that use mean pooling; BGE uses ``cls`` pooling.
    """
    if last_hidden_state.ndim != 3:
        raise EmbedderError(
            f"expected last_hidden_state of rank 3 (batch, seq, hidden), "
            f"got shape {last_hidden_state.shape}"
        )
    mask = attention_mask.astype(np.float32)[:, :, None]  # (batch, seq, 1)
    summed = (last_hidden_state * mask).sum(axis=1)  # (batch, hidden)
    # Clamp the denominator so an all-padding row never divides by zero.
    counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
    return np.ascontiguousarray(summed / counts, dtype=np.float32)


def l2_normalize(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    """L2-normalize each row so cosine similarity reduces to a dot product.

    A zero vector (norm 0) is returned unchanged rather than producing NaNs.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(vectors / safe, dtype=np.float32)


def _pool(
    method: PoolingMethod,
    last_hidden_state: NDArray[np.float32],
    attention_mask: NDArray[np.int64],
) -> NDArray[np.float32]:
    if method == "cls":
        return cls_pool(last_hidden_state)
    if method == "mean":
        return mean_pool(last_hidden_state, attention_mask)
    raise EmbedderError(f"unknown pooling method: {method!r}")  # defensive


# ---------------------------------------------------------------------------
# The embedder.
# ---------------------------------------------------------------------------


class OnnxEmbedder:
    """Embed text into normalized dense vectors using an ONNX transformer.

    Parameters
    ----------
    model_path:
        Path to the ``.onnx`` model file.
    tokenizer:
        Either a path to a ``tokenizer.json`` file or a pre-loaded
        ``tokenizers.Tokenizer`` instance.
    dimension:
        Expected output dimensionality. Validated against the first batch so a
        mismatched model/config is caught loudly rather than silently indexed.
    max_length:
        Truncate inputs to this many tokens.
    pooling:
        ``"cls"`` (default, correct for BGE) or ``"mean"``.
    normalize:
        L2-normalize output vectors (default ``True``; required for the cosine
        / dot-product distance used by the vector indexes).
    query_instruction:
        Instruction prepended to queries in :meth:`embed_query`. Set to ``""``
        to disable. Never applied to documents/passages.
    batch_size:
        Number of texts encoded per ONNX run.
    providers:
        Optional explicit onnxruntime execution providers. Defaults to
        onnxruntime's own ordering (CPU on the desktop build).
    model_id:
        Human-readable identifier recorded for provenance (which model produced
        a vector). Defaults to :data:`DEFAULT_MODEL_ID`.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        tokenizer: str | os.PathLike[str] | object,
        *,
        dimension: int = DEFAULT_DIMENSION,
        max_length: int = DEFAULT_MAX_LENGTH,
        pooling: PoolingMethod = "cls",
        normalize: bool = True,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        batch_size: int = 32,
        providers: Sequence[str] | None = None,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        # Import heavy optional deps lazily so merely importing this module (e.g.
        # for the pure pooling helpers) never requires the desktop extras.
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - exercised via packaging
            raise EmbedderError(
                "onnxruntime and tokenizers are required for OnnxEmbedder; "
                "install the 'desktop' extra (pip install 'terra[desktop]')"
            ) from exc

        model_file = Path(model_path)
        if not model_file.is_file():
            raise EmbedderError(f"ONNX model not found: {model_file}")

        if batch_size < 1:
            raise EmbedderError(f"batch_size must be >= 1, got {batch_size}")
        if max_length < 1:
            raise EmbedderError(f"max_length must be >= 1, got {max_length}")

        self._tokenizer = self._load_tokenizer(Tokenizer, tokenizer, max_length)

        session_providers = list(providers) if providers is not None else None
        self._session = ort.InferenceSession(
            str(model_file), providers=session_providers
        )
        # The model declares which inputs it actually needs; some BGE exports
        # drop ``token_type_ids``. Feed only what the graph expects.
        self._input_names = {i.name for i in self._session.get_inputs()}
        if "input_ids" not in self._input_names:
            raise EmbedderError(
                f"ONNX model is missing an 'input_ids' input; "
                f"declared inputs: {sorted(self._input_names)}"
            )

        self._dimension = dimension
        self._max_length = max_length
        self._pooling: PoolingMethod = pooling
        self._normalize = normalize
        self._query_instruction = query_instruction
        self._batch_size = batch_size
        self._model_id = model_id

    # -- construction helpers ------------------------------------------------

    @staticmethod
    def _load_tokenizer(
        tokenizer_cls: Any,
        tokenizer: str | os.PathLike[str] | object,
        max_length: int,
    ) -> Any:
        if isinstance(tokenizer, (str, os.PathLike)):
            tok_file = Path(tokenizer)
            if not tok_file.is_file():
                raise EmbedderError(f"tokenizer file not found: {tok_file}")
            tok = tokenizer_cls.from_file(str(tok_file))
        else:
            tok = tokenizer
        # Enable padding + truncation so a batch produces rectangular tensors.
        tok.enable_truncation(max_length=max_length)
        tok.enable_padding()
        return tok

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | os.PathLike[str] | None = None,
        **kwargs: object,
    ) -> OnnxEmbedder:
        """Build an embedder from a directory of weights + tokenizer.

        Looks for ``model.onnx`` (or ``onnx/model.onnx``) and ``tokenizer.json``
        in ``model_dir``. When ``model_dir`` is ``None`` it falls back to the
        :data:`MODEL_DIR_ENV` environment variable. The weights are never
        committed (large, rebuildable) — the desktop bundle / server image is
        responsible for placing them on disk.
        """
        resolved = model_dir if model_dir is not None else os.environ.get(MODEL_DIR_ENV)
        if not resolved:
            raise EmbedderError(
                "no model directory given and "
                f"{MODEL_DIR_ENV} is unset; cannot locate the ONNX embedder"
            )
        root = Path(resolved)
        model_file = root / "model.onnx"
        if not model_file.is_file():
            model_file = root / "onnx" / "model.onnx"
        tok_file = root / "tokenizer.json"
        if not model_file.is_file():
            raise EmbedderError(f"could not find model.onnx under {root}")
        if not tok_file.is_file():
            raise EmbedderError(f"could not find tokenizer.json under {root}")
        return cls(model_file, tok_file, **kwargs)  # type: ignore[arg-type]

    # -- public properties ---------------------------------------------------

    @property
    def dim(self) -> int:
        """Output vector dimensionality.

        Named ``dim`` to satisfy WS3's :class:`terra.index.embedder.Embedder`
        protocol, which this class structurally implements.
        """
        return self._dimension

    @property
    def dimension(self) -> int:
        """Alias of :attr:`dim` (explicit name used by the vector indexes)."""
        return self._dimension

    @property
    def model_id(self) -> str:
        """Identifier of the underlying model, recorded for provenance."""
        return self._model_id

    @property
    def max_length(self) -> int:
        """Maximum number of tokens per input."""
        return self._max_length

    # -- public embedding API (the embedder interface surface) ---------------

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed passages/documents (no query instruction applied)."""
        arr = self.embed(texts, is_query=False)
        result: list[list[float]] = arr.tolist()
        return result

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query (prepends the query instruction)."""
        arr = self.embed([text], is_query=True)
        result: list[float] = arr[0].tolist()
        return result

    def embed(
        self, texts: Sequence[str], *, is_query: bool = False
    ) -> NDArray[np.float32]:
        """Embed ``texts`` into an array of shape ``(len(texts), dimension)``.

        ``is_query`` prepends the configured query instruction (used for the
        asymmetric dense retrieval BGE is trained for). Raises
        :class:`EmbedderError` on empty input or a model/dimension mismatch so
        bad vectors never reach the index.
        """
        if len(texts) == 0:
            raise EmbedderError("cannot embed an empty sequence of texts")
        if any(not isinstance(t, str) for t in texts):
            raise EmbedderError("all inputs to embed() must be str")

        prepared = list(texts)
        if is_query and self._query_instruction:
            prepared = [f"{self._query_instruction} {t}" for t in prepared]

        out: list[NDArray[np.float32]] = []
        for start in range(0, len(prepared), self._batch_size):
            batch = prepared[start : start + self._batch_size]
            out.append(self._embed_batch(batch))
        result = np.concatenate(out, axis=0) if len(out) > 1 else out[0]

        if result.shape[1] != self._dimension:
            raise EmbedderError(
                f"model produced {result.shape[1]}-dim vectors but embedder is "
                f"configured for {self._dimension}; check model/config pairing"
            )
        return result

    # -- internals -----------------------------------------------------------

    def _embed_batch(self, batch: list[str]) -> NDArray[np.float32]:
        encodings = self._tokenizer.encode_batch(batch)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array(
            [e.attention_mask for e in encodings], dtype=np.int64
        )

        feeds: dict[str, NDArray[np.int64]] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.array(
                [e.type_ids for e in encodings], dtype=np.int64
            )

        outputs = self._session.run(None, feeds)
        if not outputs:
            raise EmbedderError("ONNX model returned no outputs")
        last_hidden_state = np.asarray(outputs[0], dtype=np.float32)

        pooled = _pool(self._pooling, last_hidden_state, attention_mask)
        if self._normalize:
            pooled = l2_normalize(pooled)
        return pooled
