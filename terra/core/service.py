"""Engine composition root — the production ``TerraService`` (WS9).

:func:`build_service` wires the storage-agnostic core to a concrete distribution
(desktop = SQLite + sqlite-vec + ONNX/hash embedder; server = Postgres + Qdrant)
and returns a :class:`TerraServiceImpl` that satisfies the
``terra.api.routes.TerraService`` Protocol the API layer (WS6) depends on. This
is the single seam where everything meets:

* writes  → WS1 :class:`terra.core.write_path.WritePath` (atomic md + ledger + re-index)
* search  → WS3 :class:`terra.index.retrieval.HybridRetriever` (dense + BM25 + RRF)
* reading → WS2 :mod:`terra.core.traversal` / :mod:`terra.core.layout`
* ingest  → WS4 :class:`terra.ingest.pipeline.IngestPipeline` via
  :class:`terra.core.assets.BinaryAssetWriter`
* stores  → WS5 backends, selected by ``distribution``

This module is the engine's *composition root*; it deliberately imports the API
DTOs/Protocol (the consumer contract) and the concrete backends — that coupling
is what every other module avoids, and is concentrated here on purpose.

All store I/O is async and must run on the serving event loop, so construction
(sync, no I/O) is split from :meth:`TerraServiceImpl.initialize` (async, opens
the stores) — the API runs the latter in its lifespan.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio

from terra.api.routes import (
    Case,
    CaseCreate,
    Chat,
    ChatCreate,
    InvalidRequestError,
    NoteCreate,
    NoteRef,
    NoteUpdate,
    NoteView,
    Project,
    ProjectCreate,
    ResourceNotFoundError,
    SearchRequest,
    SearchResponse,
)
from terra.core import layout, traversal
from terra.core.assets import BinaryAssetWriter
from terra.core.git_committer import GitCommitter
from terra.core.interfaces import (
    ConcurrencyError,
    MetadataStore,
    NoteNotFoundError,
    VectorIndex,
)
from terra.core.models import (
    Note,
    NoteLocation,
    Provenance,
    RetrievalChannel,
    RetrievalFilter,
    ScoredChunk,
    SearchResult,
    utcnow,
)
from terra.core.write_path import WritePath, resolve_note_path
from terra.index.embedder import Embedder
from terra.index.reindex import Reindexer
from terra.index.retrieval import HybridRetriever
from terra.ingest.documents import ExtractorError
from terra.ingest.pipeline import IngestError, IngestPipeline

__all__ = ["TerraServiceImpl", "build_service", "DEFAULT_OWNER"]

logger = logging.getLogger("terra.core.service")

# Writer identity used for the advisory single-writer lock on API-mediated
# writes. A real multi-agent deployment would thread an agent/session id here.
DEFAULT_OWNER = "terra-api"

# Sidecar holding case/project/chat display metadata (the folders are the truth;
# this just carries the name/description/timestamps the API surfaces).
_SCOPE_META = ".terra-scope.json"


def _existing_note_location(
    data_root: Path, location: NoteLocation
) -> tuple[NoteLocation, Path] | None:
    """Resolve a note's on-disk file, tolerating a wrong ``is_memory`` flag.

    A memory note lives under ``chats/<chat>/memory/`` and a working note under
    the chat root. If the ledger's ``is_memory`` is stale/unpersisted, the note
    may actually be in the other folder — so we try the recorded location first,
    then the alternate. Returns the corrected ``(location, path)`` or ``None`` if
    neither exists. Harmless once the ledger round-trips ``is_memory`` faithfully.
    """

    path = resolve_note_path(data_root, location)
    if path.exists():
        return location, path
    alt = location.model_copy(update={"is_memory": not location.is_memory})
    alt_path = resolve_note_path(data_root, alt)
    if alt_path.exists():
        return alt, alt_path
    return None


class _LedgerNoteLoader:
    """``NoteLoader`` for the re-indexer: resolves a note id to its on-disk note.

    The note's location lives in the consistency ledger; the body is read from
    the markdown file (the source of truth).
    """

    def __init__(self, store: MetadataStore, data_root: Path) -> None:
        self._store = store
        self._data_root = data_root

    async def load_note(self, note_id: str) -> Note | None:
        entry = await self._store.get_ledger_entry(note_id)
        if entry is None:
            return None
        resolved = _existing_note_location(self._data_root, entry.location)
        if resolved is None:
            return None
        return traversal.read_note_file(resolved[1])


class TerraServiceImpl:
    """Production engine facade satisfying ``terra.api.routes.TerraService``.

    Constructed by :func:`build_service`; call :meth:`initialize` on the serving
    event loop before handling requests (the API does this in its lifespan).
    """

    def __init__(
        self,
        *,
        data_root: Path,
        store: MetadataStore,
        vector_index: VectorIndex,
        embedder: Embedder,
        write_path: WritePath,
        retriever: HybridRetriever,
        reindexer: Reindexer,
        ingest_pipeline: IngestPipeline,
        owner: str = DEFAULT_OWNER,
    ) -> None:
        self._data_root = data_root
        self._store = store
        self._vector_index = vector_index
        self._embedder = embedder
        self._write_path = write_path
        self._retriever = retriever
        self._reindexer = reindexer
        self._ingest = ingest_pipeline
        self._owner = owner

    # -- introspection ------------------------------------------------------
    @property
    def embedder_model_id(self) -> str:
        """Id of the active embedder (e.g. the ONNX model, or the hash fallback)."""

        return self._embedder.model_id

    @property
    def has_semantic_embedder(self) -> bool:
        """True unless the non-semantic hashing fallback is in use.

        When ``TERRA_EMBEDDER_DIR`` is unset, :func:`build_service` falls back to
        the deterministic :class:`~terra.index.embedder.HashingEmbedder`, whose
        vectors are NOT semantic — search still runs but quality is degraded. The
        API surfaces this on ``/health`` so it is never silent.
        """

        from terra.index.embedder import HashingEmbedder

        return not isinstance(self._embedder, HashingEmbedder)

    # -- lifecycle ----------------------------------------------------------
    async def initialize(self) -> None:
        """Open/migrate the stores. Idempotent; run on the serving loop."""

        await self._store.initialize()
        await self._vector_index.initialize()

    async def aclose(self) -> None:
        """Release store/index resources."""

        await self._vector_index.close()
        await self._store.close()

    # -- scope (cases / projects / chats) -----------------------------------
    def _case_dir(self, case: str) -> Path:
        return self._data_root / "cases" / case

    def _project_dir(self, case: str, project: str) -> Path:
        return self._case_dir(case) / "projects" / project

    def _chat_dir(self, case: str, project: str, chat: str) -> Path:
        return layout.chat_dir(self._data_root, case, project, chat)

    @staticmethod
    def _write_scope_meta(
        directory: Path, *, name: str, description: str | None, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        now = utcnow().isoformat()
        meta = {
            "name": name,
            "description": description,
            "metadata": metadata,
            "created": now,
            "updated": now,
        }
        directory.mkdir(parents=True, exist_ok=True)
        (directory / _SCOPE_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    @staticmethod
    def _read_scope_meta(directory: Path, *, fallback_name: str) -> dict[str, Any]:
        path = directory / _SCOPE_META
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        # Folder created outside the API (e.g. by hand / git): synthesize meta
        # from the filesystem so the resource is still listable.
        stat = directory.stat()
        ts = datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat()
        return {
            "name": fallback_name,
            "description": None,
            "metadata": {},
            "created": ts,
            "updated": ts,
        }

    async def create_case(self, payload: CaseCreate) -> Case:
        slug = self._slug(payload.name, "case")
        meta = self._write_scope_meta(
            self._case_dir(slug),
            name=payload.name,
            description=payload.description,
            metadata=payload.metadata,
        )
        return self._as_case(slug, meta)

    async def list_cases(self) -> list[Case]:
        return [
            self._as_case(c, self._read_scope_meta(self._case_dir(c), fallback_name=c))
            for c in layout.list_cases(self._data_root)
        ]

    async def get_case(self, case_id: str) -> Case:
        d = self._case_dir(case_id)
        if not d.is_dir():
            raise ResourceNotFoundError(f"Case {case_id!r} not found.")
        return self._as_case(case_id, self._read_scope_meta(d, fallback_name=case_id))

    async def delete_case(self, case_id: str) -> None:
        d = self._case_dir(case_id)
        if not d.is_dir():
            raise ResourceNotFoundError(f"Case {case_id!r} not found.")
        # Soft, auditable delete: scopes are folders; markdown is the truth, so we
        # do not recursively purge here in v0 — only the (re-creatable) sidecar.
        (d / _SCOPE_META).unlink(missing_ok=True)

    async def create_project(self, case_id: str, payload: ProjectCreate) -> Project:
        await self.get_case(case_id)
        slug = self._slug(payload.name, "project")
        meta = self._write_scope_meta(
            self._project_dir(case_id, slug),
            name=payload.name,
            description=payload.description,
            metadata=payload.metadata,
        )
        return self._as_project(case_id, slug, meta)

    async def list_projects(self, case_id: str) -> list[Project]:
        await self.get_case(case_id)
        return [
            self._as_project(
                case_id,
                p,
                self._read_scope_meta(self._project_dir(case_id, p), fallback_name=p),
            )
            for p in layout.list_projects(self._data_root, case_id)
        ]

    async def get_project(self, case_id: str, project_id: str) -> Project:
        d = self._project_dir(case_id, project_id)
        if not d.is_dir():
            raise ResourceNotFoundError(
                f"Project {project_id!r} not found in case {case_id!r}."
            )
        return self._as_project(
            case_id, project_id, self._read_scope_meta(d, fallback_name=project_id)
        )

    async def create_chat(
        self, case_id: str, project_id: str, payload: ChatCreate
    ) -> Chat:
        await self.get_project(case_id, project_id)
        slug = self._slug(payload.name, "chat")
        chat_dir = self._chat_dir(case_id, project_id, slug)
        meta = self._write_scope_meta(
            chat_dir,
            name=payload.name,
            description=payload.description,
            metadata=payload.metadata,
        )
        # Each chat has a per-conversation memory/ folder for distilled memories.
        layout.memory_dir(
            self._data_root,
            layout.ChatLocation(case=case_id, project=project_id, chat=slug),
        ).mkdir(parents=True, exist_ok=True)
        return self._as_chat(case_id, project_id, slug, meta)

    async def list_chats(self, case_id: str, project_id: str) -> list[Chat]:
        await self.get_project(case_id, project_id)
        return [
            self._as_chat(
                case_id,
                project_id,
                ch,
                self._read_scope_meta(
                    self._chat_dir(case_id, project_id, ch), fallback_name=ch
                ),
            )
            for ch in layout.list_chats(self._data_root, case_id, project_id)
        ]

    async def get_chat(self, case_id: str, project_id: str, chat_id: str) -> Chat:
        d = self._chat_dir(case_id, project_id, chat_id)
        if not d.is_dir():
            raise ResourceNotFoundError(f"Chat {chat_id!r} not found.")
        return self._as_chat(
            case_id, project_id, chat_id, self._read_scope_meta(d, fallback_name=chat_id)
        )

    # -- notes --------------------------------------------------------------
    async def write_note(
        self, case_id: str, project_id: str, chat_id: str, payload: NoteCreate
    ) -> NoteView:
        await self.get_chat(case_id, project_id, chat_id)
        note = Note.create(
            body=payload.body,
            type=payload.type,
            tags=list(payload.tags),
            links=list(payload.links),
            source_refs=list(payload.source_refs),
            title=payload.title,
            id=payload.id,
        )
        location = NoteLocation(
            case=case_id,
            project=project_id,
            chat=chat_id,
            note_id=note.id,
            is_memory=payload.memory,
        )
        if payload.memory:
            # Distilled memory notes live in the chat's memory/ folder; ensure it
            # exists before the write path renames the file into place.
            layout.memory_dir(
                self._data_root,
                layout.ChatLocation(case=case_id, project=project_id, chat=chat_id),
            ).mkdir(parents=True, exist_ok=True)
        entry = await self._write_path.write_note(note, location, owner=self._owner)
        # Index synchronously so the note is immediately retrievable.
        await self._reindexer.reindex_note(note.id)
        return self._view(note, location, git_rev=entry.git_rev)

    async def list_notes(
        self, case_id: str, project_id: str, chat_id: str
    ) -> list[NoteView]:
        await self.get_chat(case_id, project_id, chat_id)
        chat_loc = layout.ChatLocation(case=case_id, project=project_id, chat=chat_id)
        notes = traversal.read_chat_notes(self._data_root, chat_loc)
        return [
            self._view(
                n,
                NoteLocation(
                    case=case_id, project=project_id, chat=chat_id, note_id=n.id
                ),
            )
            for n in notes
        ]

    async def _locate(self, note_id: str) -> tuple[Note, NoteLocation, str | None]:
        entry = await self._store.get_ledger_entry(note_id)
        if entry is None:
            raise NoteNotFoundError(f"Note {note_id!r} not found.")
        resolved = _existing_note_location(self._data_root, entry.location)
        if resolved is None:  # ledger row but file gone → drift
            raise NoteNotFoundError(f"Note {note_id!r} file is missing.")
        location, path = resolved
        note = traversal.read_note_file(path)
        return note, location, entry.git_rev

    async def get_note(self, note_id: str) -> NoteView:
        note, location, git_rev = await self._locate(note_id)
        return self._view(note, location, git_rev=git_rev)

    async def update_note(self, note_id: str, payload: NoteUpdate) -> NoteView:
        note, location, _ = await self._locate(note_id)
        if (
            payload.expected_content_hash is not None
            and payload.expected_content_hash != note.content_hash
        ):
            raise ConcurrencyError(
                "Stale content hash; note was modified by another writer."
            )
        updates: dict[str, object] = {}
        if payload.title is not None:
            updates["title"] = payload.title
        if payload.tags is not None:
            updates["tags"] = list(payload.tags)
        if payload.links is not None:
            updates["links"] = list(payload.links)
        if payload.source_refs is not None:
            updates["source_refs"] = list(payload.source_refs)
        if updates:
            note = note.model_copy(update=updates)
        if payload.body is not None:
            note = note.with_body(payload.body)
        entry = await self._write_path.write_note(note, location, owner=self._owner)
        await self._reindexer.reindex_note(note.id)
        return self._view(note, location, git_rev=entry.git_rev)

    async def delete_note(self, note_id: str) -> None:
        _, location, _ = await self._locate(note_id)
        await self._write_path.delete_note(note_id, location, owner=self._owner)

    async def get_backlinks(self, note_id: str) -> list[NoteRef]:
        _, location, _ = await self._locate(note_id)
        chat_loc = layout.chat_location_of(location)
        backlinks: list[NoteRef] = []
        for other in traversal.read_chat_notes(self._data_root, chat_loc):
            if note_id in other.links:
                other_loc = NoteLocation(
                    case=chat_loc.case,
                    project=chat_loc.project,
                    chat=chat_loc.chat,
                    note_id=other.id,
                )
                backlinks.append(
                    NoteRef(id=other.id, title=other.title, file_path=other_loc.relpath)
                )
        return backlinks

    # -- ingestion ----------------------------------------------------------
    async def ingest(
        self,
        case_id: str,
        project_id: str,
        chat_id: str,
        *,
        filename: str,
        content_type: str | None,
        data: bytes,
    ) -> NoteView:
        await self.get_chat(case_id, project_id, chat_id)
        # The ingest pipeline is synchronous and its writer bridges back to the
        # async write path via anyio.from_thread — so it must run in a worker
        # thread started by anyio.to_thread.run_sync.
        try:
            result = await anyio.to_thread.run_sync(
                lambda: self._ingest.ingest(
                    data,
                    case=case_id,
                    project=project_id,
                    chat=chat_id,
                    filename=filename,
                )
            )
        except (IngestError, ExtractorError) as exc:
            # Unsupported/empty/unextractable file is a client error, not a 5xx.
            raise InvalidRequestError(f"Could not ingest {filename!r}: {exc}") from exc
        note = result.note
        await self._reindexer.reindex_note(note.id)
        location = NoteLocation(
            case=case_id, project=project_id, chat=chat_id, note_id=note.id
        )
        return self._view(note, location)

    # -- retrieval ----------------------------------------------------------
    async def search(self, request: SearchRequest) -> SearchResponse:
        f = request.to_filter()
        if request.mode == "keyword":
            results = list(
                await self._store.keyword_search(
                    request.query, filters=f, limit=request.limit
                )
            )
        elif request.mode == "dense":
            results = await self._dense_search(request.query, f, request.limit)
        else:  # hybrid (default): dense + BM25 fused with RRF
            results = list(
                await self._retriever.search(
                    request.query, filters=f, limit=request.limit
                )
            )
        return SearchResponse(
            query=request.query, mode=request.mode, results=results, total=len(results)
        )

    async def _resolve_note_ids(self, f: RetrievalFilter) -> list[str] | None:
        """Resolve a metadata filter to the allowed note ids (relational truth).

        Returns ``None`` when the filter is empty (no restriction), matching the
        VectorIndex contract where ``note_ids=None`` means "search everything".
        """

        if not (
            f.case
            or f.project
            or f.chat
            or f.tags
            or f.note_types
            or f.created_after
            or f.created_before
        ):
            return None
        entries = await self._store.list_ledger_entries(scope=f)
        return [e.note_id for e in entries]

    async def _dense_search(
        self, query: str, f: RetrievalFilter, limit: int
    ) -> list[SearchResult]:
        query_vector = self._embedder.embed_query(query)
        note_ids = await self._resolve_note_ids(f)
        scored = await self._vector_index.search(
            query_vector, note_ids=note_ids, filters=f, limit=max(limit * 4, limit)
        )
        # Collapse chunk-level hits to the best chunk per note.
        best: dict[str, ScoredChunk] = {}
        for chunk in scored:
            current = best.get(chunk.note_id)
            if current is None or chunk.score > current.score:
                best[chunk.note_id] = chunk
        ranked = sorted(best.values(), key=lambda c: c.score, reverse=True)[:limit]
        return [
            SearchResult(
                note_id=c.note_id,
                score=c.score,
                provenance=c.provenance,
                snippet=c.text[:280],
                matched_channels=[RetrievalChannel.dense],
            )
            for c in ranked
        ]

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _slug(name: str, kind: str) -> str:
        slug = layout.slugify(name)
        if not slug:
            raise ResourceNotFoundError(f"Cannot derive a valid {kind} slug from {name!r}.")
        return layout.validate_slug(slug, kind=kind)

    def _provenance(
        self, note: Note, location: NoteLocation, git_rev: str | None = None
    ) -> Provenance:
        return Provenance(
            note_id=note.id,
            file_path=location.relpath,
            git_rev=git_rev,
            heading_breadcrumb=[],
            chunk_id=None,
        )

    def _view(
        self, note: Note, location: NoteLocation, git_rev: str | None = None
    ) -> NoteView:
        return NoteView(
            note=note,
            location=location,
            provenance=self._provenance(note, location, git_rev),
        )

    @staticmethod
    def _as_case(case_id: str, meta: dict[str, Any]) -> Case:
        return Case(
            id=case_id,
            name=meta.get("name", case_id),
            description=meta.get("description"),
            created=meta["created"],
            updated=meta["updated"],
            metadata=meta.get("metadata", {}),
        )

    @staticmethod
    def _as_project(case_id: str, project_id: str, meta: dict[str, Any]) -> Project:
        return Project(
            id=project_id,
            case_id=case_id,
            name=meta.get("name", project_id),
            description=meta.get("description"),
            created=meta["created"],
            updated=meta["updated"],
            metadata=meta.get("metadata", {}),
        )

    @staticmethod
    def _as_chat(case_id: str, project_id: str, chat_id: str, meta: dict[str, Any]) -> Chat:
        return Chat(
            id=chat_id,
            case_id=case_id,
            project_id=project_id,
            name=meta.get("name", chat_id),
            description=meta.get("description"),
            created=meta["created"],
            updated=meta["updated"],
            metadata=meta.get("metadata", {}),
        )


def _build_embedder() -> Embedder:
    """Pick the embedder: ONNX when a model dir is configured, else a hash fallback.

    The hashing embedder is deterministic and dependency-free — it keeps the
    engine running non-degraded (and tests fast) without bundling ONNX model
    files; semantic quality requires the real ONNX model via ``TERRA_EMBEDDER_DIR``.
    """

    model_dir = os.environ.get("TERRA_EMBEDDER_DIR")
    if model_dir:
        try:
            from terra.stores.onnx_embedder import OnnxEmbedder

            return OnnxEmbedder.from_pretrained(model_dir)
        except Exception as exc:  # noqa: BLE001 - any failure should fall back, logged
            logger.warning(
                "ONNX embedder unavailable (%s); falling back to HashingEmbedder", exc
            )
    from terra.index.embedder import HashingEmbedder

    return HashingEmbedder()


def build_service(
    *,
    data_dir: str | os.PathLike[str] | None = None,
    distribution: str | None = None,
    embedder: Embedder | None = None,
) -> TerraServiceImpl:
    """Construct the production engine service for a distribution.

    Args:
        data_dir: Root for the markdown tree + embedded stores. Falls back to
            ``$TERRA_DATA_DIR`` then ``~/.terra``.
        distribution: ``"desktop"`` (SQLite + sqlite-vec) or ``"server"``
            (Postgres + Qdrant). Falls back to ``$TERRA_DISTRIBUTION`` then
            ``"desktop"``.
        embedder: Override the embedder (mainly for tests).

    Returns:
        A :class:`TerraServiceImpl`. Call :meth:`TerraServiceImpl.initialize`
        on the serving event loop before use.
    """

    data_root = Path(data_dir or os.environ.get("TERRA_DATA_DIR") or (Path.home() / ".terra"))
    data_root.mkdir(parents=True, exist_ok=True)
    dist = (distribution or os.environ.get("TERRA_DISTRIBUTION") or "desktop").lower()

    emb = embedder or _build_embedder()
    dim = emb.dim

    store: MetadataStore
    vector_index: VectorIndex
    if dist == "server":
        from terra.stores.postgres_store import PostgresStore
        from terra.stores.qdrant_index import QdrantIndex

        dsn = os.environ.get("TERRA_POSTGRES_DSN")
        store = PostgresStore(dsn, data_root=data_root)
        qdrant_url = os.environ.get("TERRA_QDRANT_URL")
        vector_index = (
            QdrantIndex(embedding_dim=dim, url=qdrant_url)
            if qdrant_url
            else QdrantIndex(embedding_dim=dim, location=":memory:")
        )
    else:
        from terra.stores.embedded_vector import SqliteVecIndex
        from terra.stores.sqlite_store import SqliteStore

        db_path = data_root / "terra.sqlite"
        store = SqliteStore(db_path, data_root=data_root)
        vector_index = SqliteVecIndex(db_path, embedding_dim=dim)

    # Git is the audit trail: the committer commits each markdown write and the
    # returned SHA lands in the ledger -> Provenance.git_rev (the auditability
    # moat). If git is missing/errors it logs and returns None — writes stay
    # durable, git_rev is just null.
    write_path = WritePath(
        store, vector_index, data_root=data_root, committer=GitCommitter(data_root)
    )
    retriever = HybridRetriever(vector_index, store, emb)
    reindexer = Reindexer(
        vector_index, store, emb, _LedgerNoteLoader(store, data_root)
    )
    ingest_pipeline = IngestPipeline(
        BinaryAssetWriter(write_path, data_root=data_root, owner=DEFAULT_OWNER)
    )

    return TerraServiceImpl(
        data_root=data_root,
        store=store,
        vector_index=vector_index,
        embedder=emb,
        write_path=write_path,
        retriever=retriever,
        reindexer=reindexer,
        ingest_pipeline=ingest_pipeline,
    )
