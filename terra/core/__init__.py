"""Terra core: the storage-agnostic engine.

This package owns the shared contracts that every workstream builds against:

* :mod:`terra.core.models` — the typed data model (notes, frontmatter, provenance,
  search results, the consistency ledger).
* :mod:`terra.core.interfaces` — the ``MetadataStore`` and ``VectorIndex`` abstract
  base classes. The core never imports a concrete backend; storage is injected.

Nothing in :mod:`terra.core` may import from :mod:`terra.stores` (the concrete
backends) or from any server/desktop-specific module. Dependencies point inward.
"""

from terra.core import interfaces, models
from terra.core.git_committer import GitCommitter

__all__ = ["GitCommitter", "interfaces", "models"]
