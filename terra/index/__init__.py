"""Terra index tier — the derived, rebuildable semantic layer (WS3).

This package owns everything that turns the markdown source of truth into a
queryable hybrid-retrieval index, **always behind** the ``VectorIndex`` and
``MetadataStore`` interfaces declared in :mod:`terra.core.interfaces`:

* :mod:`terra.index.chunking` — structure-aware chunking on markdown ATX headers,
  producing atomic, breadcrumb-tagged chunks (small-to-big parent/child).
* :mod:`terra.index.embedder` — the index-tier ``Embedder`` protocol plus a
  deterministic, dependency-free fallback. The production ONNX embedder
  (``bge-small-en-v1.5``, 384-dim, no torch) is provided by the storage tier and
  injected through this protocol.
* :mod:`terra.index.retrieval` — hybrid retrieval: dense (``VectorIndex``) +
  BM25/keyword (``MetadataStore`` FTS) + metadata pre-filter, fused with
  Reciprocal Rank Fusion. Every result carries provenance.
* :mod:`terra.index.reindex` — the re-index pipeline that (re)builds the vector
  index from the markdown notes. Markdown is authoritative; this tier is always
  rebuildable from it.

The index tier never owns the source of truth and never writes markdown or the
relational store directly — all store mutations go through WS1's write API.

Import submodules directly (``from terra.index.embedder import Embedder``). This package
``__init__`` deliberately stays **side-effect-free** — it does not eagerly import the
submodules — so consumers that only need one piece (e.g. WS5 importing the ``Embedder``
protocol) don't transitively pull in the retrieval/re-index modules and their dependencies.
"""
