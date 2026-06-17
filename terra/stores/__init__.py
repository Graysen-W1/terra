"""Terra storage backends (WS5).

Concrete implementations of the Phase-0 ``MetadataStore`` and ``VectorIndex``
interfaces, plus the ONNX embedder, kept out of the storage-agnostic core:

* **Server distribution** — Postgres (operational tier) + Qdrant (vector index).
* **Desktop distribution** — SQLite (operational tier) + sqlite-vec (embedded
  vector index) + the ONNX embedder.

Markdown on disk is the source of truth in both; these backends are the derived
operational/index tiers. Concrete backends import optional extras lazily, so
merely importing this package never pulls in server/desktop dependencies.

The :class:`~terra.stores.onnx_embedder.OnnxEmbedder` has no heavy import-time
dependencies of its own beyond numpy, so it is re-exported here for convenience.
Store classes are imported lazily via :func:`__getattr__` to keep this package's
import free of optional backend dependencies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from terra.stores.onnx_embedder import (
    DEFAULT_DIMENSION,
    DEFAULT_MODEL_ID,
    EmbedderError,
    OnnxEmbedder,
)

if TYPE_CHECKING:
    pass

__all__ = [
    "DEFAULT_DIMENSION",
    "DEFAULT_MODEL_ID",
    "EmbedderError",
    "OnnxEmbedder",
    # Store backends (lazily importable; require server/desktop extras):
    "PostgresStore",
    "QdrantIndex",
    "SqliteStore",
    "SqliteVecIndex",
]

# Map exported store names to their defining module. Imported on first access so
# `import terra.stores` does not require asyncpg/qdrant-client/sqlite-vec.
_LAZY: dict[str, str] = {
    "PostgresStore": "terra.stores.postgres_store",
    "QdrantIndex": "terra.stores.qdrant_index",
    "SqliteStore": "terra.stores.sqlite_store",
    "SqliteVecIndex": "terra.stores.embedded_vector",
}


def __getattr__(name: str) -> Any:
    module_path = _LAZY.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, name)
