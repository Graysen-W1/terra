"""Server-distribution vector index for Terra (WS5).

Implements :class:`terra.core.interfaces.VectorIndex` on **Qdrant** — the index
tier for the multi-user, on-prem Docker form. Qdrant's Query API natively fuses
dense + sparse (BM25) channels, but in Terra the lexical leg lives in Postgres
(:class:`~terra.stores.postgres_store.PostgresStore`), so this index owns only the
dense channel; fusion (RRF) happens in WS3.

Mirrors the embedded :class:`~terra.stores.embedded_vector.SqliteVecIndex`:

* chunks are keyed by ``chunk_id``; a whole note's chunks are replaced/deleted as
  a unit (filter on the ``note_id`` payload), so re-index is idempotent/crash-safe;
* scope is enforced via the ``note_ids`` allowlist (Option A) the caller resolves
  relationally — the index never becomes a second source of scope truth;
* cosine distance, so the returned score is already "higher = better" for fusion.

Qdrant point ids must be ints or UUIDs; ``chunk_id`` is an arbitrary string, so it
is mapped to a deterministic UUIDv5 (same chunk_id → same point id → idempotent
overwrite) and the original ``chunk_id`` is preserved in the payload.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

from terra.core.interfaces import StoreError, VectorIndex
from terra.core.models import (
    EmbeddedChunk,
    Provenance,
    RetrievalChannel,
    RetrievalFilter,
    ScoredChunk,
)

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient

# Namespace for deriving stable point UUIDs from chunk ids. Fixed forever so a
# rebuild produces the same ids (idempotent overwrite, no duplicate points).
_POINT_NAMESPACE = uuid.UUID("8f4b2c7e-0a1d-4b3c-9e6f-7a2b1c3d4e5f")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


class QdrantIndex(VectorIndex):
    """Qdrant implementation of :class:`VectorIndex` for the server form.

    Parameters
    ----------
    collection:
        Qdrant collection name.
    embedding_dim:
        Vector width; the collection is created with this size and cosine distance.
    url / api_key / location:
        Connection options forwarded to ``AsyncQdrantClient``. Use
        ``location=":memory:"`` for tests (no server). Provide exactly one of
        ``url`` or ``location``.
    client:
        Inject a pre-built ``AsyncQdrantClient`` (e.g. a shared client); takes
        precedence over ``url``/``location``.
    """

    def __init__(
        self,
        *,
        collection: str = "terra_chunks",
        embedding_dim: int,
        url: str | None = None,
        api_key: str | None = None,
        location: str | None = None,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        if embedding_dim < 1:
            raise StoreError(f"embedding_dim must be >= 1, got {embedding_dim}")
        self._collection = collection
        self._embedding_dim = embedding_dim
        self._url = url
        self._api_key = api_key
        self._location = location
        self._client = client
        self._owns_client = client is None

    # -- lifecycle ----------------------------------------------------------

    async def initialize(self) -> None:
        try:
            from qdrant_client import AsyncQdrantClient, models
        except ImportError as exc:  # pragma: no cover - exercised via packaging
            raise StoreError(
                "qdrant-client is required for the Qdrant index; install the "
                "'server' extra (pip install 'terra[server]')"
            ) from exc

        if self._client is None:
            if self._url is None and self._location is None:
                raise StoreError("QdrantIndex needs a url or location (or a client)")
            self._client = AsyncQdrantClient(
                url=self._url, api_key=self._api_key, location=self._location
            )
        client = self._client
        if not await client.collection_exists(self._collection):
            await client.create_collection(
                self._collection,
                vectors_config=models.VectorParams(
                    size=self._embedding_dim, distance=models.Distance.COSINE
                ),
            )
            # Index the note_id payload so the allowlist filter is efficient.
            await client.create_payload_index(
                self._collection,
                field_name="note_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.close()
            self._client = None

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _require(self) -> AsyncQdrantClient:
        if self._client is None:
            raise StoreError("Qdrant index is not initialized; call initialize()")
        return self._client

    # -- mutations (idempotent, keyed by note_id) --------------------------

    async def upsert_note_chunks(
        self, note_id: str, chunks: Sequence[EmbeddedChunk]
    ) -> None:
        from qdrant_client import models

        for ec in chunks:
            if len(ec.vector) != self._embedding_dim:
                raise StoreError(
                    f"chunk {ec.chunk.chunk_id} has {len(ec.vector)}-dim vector; "
                    f"index dimension is {self._embedding_dim}"
                )
            if ec.chunk.note_id != note_id:
                raise StoreError(
                    f"chunk {ec.chunk.chunk_id} note_id {ec.chunk.note_id!r} != "
                    f"upsert note_id {note_id!r}"
                )
        client = self._require()
        # Replace-by-note: drop the note's existing points first, then upsert the
        # new set. Point ids are deterministic so a retry overwrites in place.
        await self._delete_by_note(note_id)
        if not chunks:
            return
        points = [
            models.PointStruct(
                id=_point_id(ec.chunk.chunk_id),
                vector=list(ec.vector),
                payload={
                    "chunk_id": ec.chunk.chunk_id,
                    "note_id": note_id,
                    "ordinal": ec.chunk.ordinal,
                    "text": ec.chunk.text,
                    "heading_breadcrumb": ec.chunk.heading_breadcrumb,
                },
            )
            for ec in chunks
        ]
        await client.upsert(self._collection, points=points, wait=True)

    async def delete_note(self, note_id: str) -> None:
        await self._delete_by_note(note_id)

    async def _delete_by_note(self, note_id: str) -> None:
        from qdrant_client import models

        client = self._require()
        await client.delete(
            self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="note_id", match=models.MatchValue(value=note_id)
                        )
                    ]
                )
            ),
            wait=True,
        )

    async def clear(self) -> None:
        from qdrant_client import models

        client = self._require()
        # An empty filter selects every point.
        await client.delete(
            self._collection,
            points_selector=models.FilterSelector(filter=models.Filter()),
            wait=True,
        )

    # -- query --------------------------------------------------------------

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        note_ids: Collection[str] | None = None,
        filters: RetrievalFilter | None = None,
        limit: int = 20,
    ) -> Sequence[ScoredChunk]:
        from qdrant_client import models

        if len(query_vector) != self._embedding_dim:
            raise StoreError(
                f"query vector is {len(query_vector)}-dim; index dimension is "
                f"{self._embedding_dim}"
            )
        if limit < 1:
            return []
        if note_ids is not None and len(note_ids) == 0:
            return []

        query_filter = None
        if note_ids is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="note_id", match=models.MatchAny(any=list(note_ids))
                    )
                ]
            )

        client = self._require()
        response = await client.query_points(
            self._collection,
            query=list(query_vector),
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )

        results: list[ScoredChunk] = []
        for point in response.points:
            payload: dict[str, Any] = point.payload or {}
            note = str(payload.get("note_id", ""))
            chunk_id = str(payload.get("chunk_id", point.id))
            breadcrumb = payload.get("heading_breadcrumb") or []
            results.append(
                ScoredChunk(
                    chunk_id=chunk_id,
                    note_id=note,
                    # Cosine distance collection -> score is cosine similarity.
                    score=float(point.score),
                    channel=RetrievalChannel.dense,
                    text=str(payload.get("text", "")),
                    provenance=Provenance(
                        note_id=note,
                        file_path="",  # filled by the fusion layer from the ledger
                        heading_breadcrumb=list(breadcrumb),
                        chunk_id=chunk_id,
                    ),
                )
            )
        return results

    async def count(self) -> int:
        client = self._require()
        result = await client.count(self._collection)
        return int(result.count)
