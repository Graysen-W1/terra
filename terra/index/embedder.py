"""The index-tier embedding contract and a dependency-free fallback.

Terra is **model-agnostic** and **local-first**: the index tier never hard-codes a
specific embedding model. It depends only on the small :class:`Embedder` protocol
below — "give me unit-norm vectors for these texts". The production embedder is
``bge-small-en-v1.5`` (384-dim) run through ONNX Runtime (**no torch**, to keep the
desktop ``.dmg`` lean); it lives in the storage tier (``terra/stores``, WS5) and is
injected here through this protocol.

This module also ships :class:`HashingEmbedder`, a deterministic, zero-dependency
embedder used by tests and as a graceful fallback when no model is configured. It is
**not** semantically meaningful — it exists so the whole retrieval pipeline (chunking
→ embed → index → fuse) is exercisable and the BM25/keyword leg keeps working even
with no model present. Production deployments must inject a real embedder.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

# bge-small-en-v1.5 output dimensionality. Kept as the project-wide default so the
# fallback embedder and any persisted index agree on vector width.
DEFAULT_EMBEDDING_DIM = 384


@runtime_checkable
class Embedder(Protocol):
    """A pluggable text embedder.

    Implementations MUST return L2-normalised vectors (so a dot product is cosine
    similarity) of a fixed :attr:`dim`. ``embed_documents`` and ``embed_query`` are
    separate so asymmetric models (instruction-prefixed queries, e.g. bge's
    "Represent this sentence…") can specialise; symmetric models may delegate one to
    the other.
    """

    @property
    def model_id(self) -> str:
        """Stable identifier of the model+revision (e.g. ``"bge-small-en-v1.5"``).

        Recorded in the consistency ledger so that swapping the embedder forces a
        re-index of every note built with the old one.
        """
        ...

    @property
    def dim(self) -> int:
        """Dimensionality of the produced vectors."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of note/chunk texts for indexing."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string for retrieval."""
        ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors.

    Robust to non-normalised input (divides by the norms). Returns 0.0 if either
    vector is all-zero. Raises on dimension mismatch — a silent mismatch would
    corrupt ranking, so we fail loudly.
    """
    if len(a) != len(b):
        raise ValueError(f"vector dimension mismatch: {len(a)} != {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _l2_normalise(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


class HashingEmbedder:
    """Deterministic, dependency-free fallback embedder (NOT semantic).

    Maps tokens into a fixed-width vector via feature hashing (the "hashing trick"),
    then L2-normalises. Identical text always yields an identical vector, and texts
    sharing tokens get non-zero similarity, which is enough to exercise the dense
    retrieval leg end-to-end in tests and offline tooling. It does **not** capture
    meaning; never ship it as the production embedder.
    """

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self._dim = dim

    @property
    def model_id(self) -> str:
        # The dim is part of the id so an index built at one width never silently
        # mixes with another, and so the ledger can detect the change and re-index.
        return f"hashing-fallback-{self._dim}d"

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in text.lower().split():
            digest = hashlib.sha1(token.encode("utf-8")).digest()  # noqa: S324  (not security)
            bucket = int.from_bytes(digest[:4], "big") % self._dim
            # Sign bit from a second byte decorrelates collisions a little.
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign
        return _l2_normalise(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)
