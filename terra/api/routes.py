"""HTTP surface for Terra's public API (WS6).

This module defines Terra's *public contract* in three parts:

1.  **Typed pydantic request/response models** — the wire DTOs. Where the core
    already defines a canonical type (:class:`terra.core.models.Note`,
    ``Provenance``, ``SourceRef``, ``NoteType``, ``RetrievalFilter``,
    ``SearchResult`` …) the API **reuses it** rather than redefining it, so the
    HTTP layer never drifts from the engine. Only resources the core does not
    model (cases/projects/chats and request bodies) are defined here.
2.  **The :class:`TerraService` Protocol** — the narrow, *async* facade the HTTP
    layer needs from the engine. The API depends on this abstraction, not on
    WS1's ``write_path``, WS2's ``traversal`` or WS3's retrieval internals.
    Production wiring (see :mod:`terra.api.app`) adapts those concrete modules
    to this Protocol; tests supply an in-memory fake.
3.  **The :class:`fastapi.APIRouter`** wiring those models to async handlers.

Design rules (from the project conventions):

* Every store mutation goes through the service, which in production routes note
  writes through WS1's write path *only* — the HTTP layer never touches the
  markdown / relational / vector stores directly.
* Every retrieval result carries provenance (file path + git rev + note id +
  heading breadcrumb), preserved end-to-end.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Protocol, cast, runtime_checkable

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from pydantic import BaseModel, ConfigDict, Field

from terra.core.models import (
    Note,
    NoteLocation,
    NoteType,
    Provenance,
    RetrievalFilter,
    SearchResult,
    SourceRef,
)

# ---------------------------------------------------------------------------
# API-layer errors. These cover concerns the core engine does not raise (HTTP
# resource lookup, request validation, engine-not-wired). Core engine errors
# (``terra.core.interfaces.TerraError`` subclasses such as NoteNotFoundError,
# LockHeldError, ConcurrencyError) are mapped to HTTP status codes separately in
# ``terra.api.app`` — the API never re-wraps them.
# ---------------------------------------------------------------------------


class TerraAPIError(Exception):
    """Base class for API-layer errors that map cleanly onto an HTTP response.

    Attributes:
        message: Human-readable description, safe to return to the caller.
        code: Stable machine-readable error code (snake_case).
        status_code: HTTP status the API should respond with.
        details: Optional structured context.
    """

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ResourceNotFoundError(TerraAPIError):
    """A requested case/project/chat does not exist."""

    status_code = status.HTTP_404_NOT_FOUND
    code = "not_found"


class InvalidRequestError(TerraAPIError):
    """The request is semantically invalid beyond pydantic schema validation."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "invalid_request"


class PayloadTooLargeError(TerraAPIError):
    """An upload exceeded the maximum allowed size (DoS guard for the server form)."""

    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    code = "payload_too_large"


class ServiceUnavailableError(TerraAPIError):
    """The engine is not wired yet (e.g. foundation/WS1 not installed)."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "service_unavailable"


# ---------------------------------------------------------------------------
# Wire models. Resource bodies + responses the core does not already model.
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    """Uniform error envelope returned for every non-2xx response."""

    code: str = Field(..., description="Stable machine-readable error code.")
    message: str = Field(..., description="Human-readable error description.")
    details: dict[str, Any] = Field(
        default_factory=dict, description="Optional structured context."
    )


class CaseCreate(BaseModel):
    """Request body to create a case (top of the hierarchy)."""

    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Case(BaseModel):
    """A case: ``cases/<case>/`` on disk. ``id`` is the on-disk slug."""

    id: str
    name: str
    description: str | None = None
    created: datetime
    updated: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProjectCreate(BaseModel):
    """Request body to create a project within a case."""

    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Project(BaseModel):
    """A project: ``cases/<case>/projects/<project>/`` on disk."""

    id: str
    case_id: str
    name: str
    description: str | None = None
    created: datetime
    updated: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatCreate(BaseModel):
    """Request body to create a chat within a project."""

    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chat(BaseModel):
    """A chat: ``.../chats/<chat>/`` plus its per-chat ``memory/`` folder."""

    id: str
    case_id: str
    project_id: str
    name: str
    description: str | None = None
    created: datetime
    updated: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class NoteCreate(BaseModel):
    """Request body to write a new atomic markdown note.

    Mirrors the writable surface of :class:`terra.core.models.Note`; the engine
    computes ``id`` (if omitted), ``content_hash``, and timestamps. Writes always
    go through the service (WS1 write path) — the API never writes files directly.
    """

    model_config = ConfigDict(extra="forbid")

    id: str | None = Field(
        default=None,
        description="Optional explicit note id (UUIDv7); the engine assigns one if omitted.",
    )
    type: NoteType = NoteType.note
    title: str | None = Field(default=None, max_length=300)
    body: str = Field(..., description="Markdown body of the note.")
    tags: list[str] = Field(default_factory=list)
    links: list[str] = Field(
        default_factory=list,
        description="Target note ids this note links to ([[note-id]]).",
    )
    source_refs: list[SourceRef] = Field(default_factory=list)
    memory: bool = Field(
        default=False,
        description=(
            "If true, write this as a distilled memory note under the chat's "
            "memory/ folder (vs the chat root). Memory notes are the per-chat "
            "saved context agents traverse for prior knowledge."
        ),
    )


class NoteUpdate(BaseModel):
    """Request body to update an existing note (partial; through the write path)."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    body: str | None = None
    tags: list[str] | None = None
    links: list[str] | None = None
    source_refs: list[SourceRef] | None = None
    expected_content_hash: str | None = Field(
        default=None,
        description=(
            "Optimistic-concurrency guard: if set and it does not match the "
            "stored content hash, the write is rejected with 409."
        ),
    )


class NoteRef(BaseModel):
    """A lightweight reference to a note (used for backlinks)."""

    id: str
    title: str | None = None
    file_path: str | None = None


class NoteView(BaseModel):
    """API response for a note: the canonical core note plus where it lives.

    Composes the engine's :class:`~terra.core.models.Note` (frontmatter + body)
    with its :class:`~terra.core.models.NoteLocation` and full
    :class:`~terra.core.models.Provenance`, so callers get the content *and* the
    audit trail in one payload without the API re-modelling the note.
    """

    note: Note
    location: NoteLocation
    provenance: Provenance


# Max bytes accepted by POST /ingest. Bounds memory use so a huge upload cannot
# exhaust the server form's RAM (Reviewer 2 / Coordinator DoS note). Generous for
# the single-user desktop; the server form may tune this.
MAX_INGEST_BYTES = 50 * 1024 * 1024  # 50 MiB


async def _read_upload_bounded(file: UploadFile, *, limit: int) -> bytes:
    """Read an upload into memory, rejecting anything over ``limit`` bytes.

    Reads incrementally and aborts as soon as the cap is exceeded, so an
    oversized upload cannot exhaust memory before a post-hoc length check.
    """

    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(1 << 20):  # 1 MiB at a time
        total += len(chunk)
        if total > limit:
            raise PayloadTooLargeError(
                f"Upload exceeds the maximum of {limit} bytes.",
                details={"max_bytes": limit},
            )
        chunks.append(chunk)
    return b"".join(chunks)


SearchMode = Literal["hybrid", "dense", "keyword"]


class SearchRequest(BaseModel):
    """Hybrid-search request: dense + BM25 + metadata pre-filter, RRF-fused.

    The scope/tag/type/date fields map onto the engine's
    :class:`~terra.core.models.RetrievalFilter`, which is applied relationally
    (never by the vector index alone) before fusion.
    """

    query: str = Field(..., min_length=1)
    case_id: str | None = None
    project_id: str | None = None
    chat_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    note_types: list[NoteType] = Field(default_factory=list)
    created_after: datetime | None = None
    created_before: datetime | None = None
    limit: int = Field(default=10, ge=1, le=100)
    mode: SearchMode = "hybrid"

    def to_filter(self) -> RetrievalFilter:
        """Build the core :class:`RetrievalFilter` for this request's scope."""

        return RetrievalFilter(
            case=self.case_id,
            project=self.project_id,
            chat=self.chat_id,
            tags=list(self.tags),
            note_types=list(self.note_types),
            created_after=self.created_after,
            created_before=self.created_before,
        )


class SearchResponse(BaseModel):
    """Hybrid-search response: fused, provenance-carrying results."""

    query: str
    mode: SearchMode
    results: list[SearchResult]
    total: int


class HealthResponse(BaseModel):
    """Liveness/readiness payload."""

    status: Literal["ok", "degraded"]
    service_ready: bool
    version: str


# ---------------------------------------------------------------------------
# Service facade. The HTTP layer depends only on this (async) Protocol.
# ---------------------------------------------------------------------------


@runtime_checkable
class TerraService(Protocol):
    """The narrow, async facade the API needs from the Terra engine.

    Implementations:

    * **Production** (:func:`terra.api.app.build_default_service`) adapts WS1's
      write path, WS2's traversal/layout, and WS3's hybrid retrieval to this
      Protocol. All note writes go through WS1's write path only.
    * **Tests** supply an in-memory fake (see ``tests/test_api.py``).

    Methods raise either API-layer errors (:class:`ResourceNotFoundError`) or
    core engine errors (``terra.core.interfaces.NoteNotFoundError``,
    ``LockHeldError``, ``ConcurrencyError``) — both are mapped to HTTP responses
    by the app.
    """

    # -- cases --------------------------------------------------------------
    async def create_case(self, payload: CaseCreate) -> Case: ...

    async def list_cases(self) -> list[Case]: ...

    async def get_case(self, case_id: str) -> Case: ...

    async def delete_case(self, case_id: str) -> None: ...

    # -- projects -----------------------------------------------------------
    async def create_project(self, case_id: str, payload: ProjectCreate) -> Project: ...

    async def list_projects(self, case_id: str) -> list[Project]: ...

    async def get_project(self, case_id: str, project_id: str) -> Project: ...

    # -- chats --------------------------------------------------------------
    async def create_chat(
        self, case_id: str, project_id: str, payload: ChatCreate
    ) -> Chat: ...

    async def list_chats(self, case_id: str, project_id: str) -> list[Chat]: ...

    async def get_chat(self, case_id: str, project_id: str, chat_id: str) -> Chat: ...

    # -- notes (writes go through WS1 write path) ---------------------------
    async def write_note(
        self, case_id: str, project_id: str, chat_id: str, payload: NoteCreate
    ) -> NoteView: ...

    async def list_notes(
        self, case_id: str, project_id: str, chat_id: str
    ) -> list[NoteView]: ...

    async def get_note(self, note_id: str) -> NoteView: ...

    async def update_note(self, note_id: str, payload: NoteUpdate) -> NoteView: ...

    async def delete_note(self, note_id: str) -> None: ...

    async def get_backlinks(self, note_id: str) -> list[NoteRef]: ...

    # -- ingestion (document/image -> markdown note + preserved binary) -----
    async def ingest(
        self,
        case_id: str,
        project_id: str,
        chat_id: str,
        *,
        filename: str,
        content_type: str | None,
        data: bytes,
    ) -> NoteView: ...

    # -- retrieval ----------------------------------------------------------
    async def search(self, request: SearchRequest) -> SearchResponse: ...


# ---------------------------------------------------------------------------
# Dependency wiring.
# ---------------------------------------------------------------------------


def get_service(request: Request) -> TerraService:
    """Resolve the configured :class:`TerraService` from app state.

    Raises:
        ServiceUnavailableError: if no service was configured on the app.
    """

    service = getattr(request.app.state, "service", None)
    if service is None:
        raise ServiceUnavailableError("Terra service is not configured.")
    return cast(TerraService, service)


ServiceDep = Annotated[TerraService, Depends(get_service)]


# ---------------------------------------------------------------------------
# Router.
# ---------------------------------------------------------------------------


def build_router() -> APIRouter:
    """Construct the versioned API router (mounted under ``/v1`` by the app)."""

    router = APIRouter()

    # -- cases --------------------------------------------------------------
    @router.post(
        "/cases",
        response_model=Case,
        status_code=status.HTTP_201_CREATED,
        tags=["cases"],
        summary="Create a case",
    )
    async def create_case(payload: CaseCreate, service: ServiceDep) -> Case:
        return await service.create_case(payload)

    @router.get("/cases", response_model=list[Case], tags=["cases"], summary="List cases")
    async def list_cases(service: ServiceDep) -> list[Case]:
        return await service.list_cases()

    @router.get(
        "/cases/{case_id}", response_model=Case, tags=["cases"], summary="Get a case"
    )
    async def get_case(case_id: str, service: ServiceDep) -> Case:
        return await service.get_case(case_id)

    @router.delete(
        "/cases/{case_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["cases"],
        summary="Delete a case",
    )
    async def delete_case(case_id: str, service: ServiceDep) -> None:
        await service.delete_case(case_id)

    # -- projects -----------------------------------------------------------
    @router.post(
        "/cases/{case_id}/projects",
        response_model=Project,
        status_code=status.HTTP_201_CREATED,
        tags=["projects"],
        summary="Create a project",
    )
    async def create_project(
        case_id: str, payload: ProjectCreate, service: ServiceDep
    ) -> Project:
        return await service.create_project(case_id, payload)

    @router.get(
        "/cases/{case_id}/projects",
        response_model=list[Project],
        tags=["projects"],
        summary="List projects in a case",
    )
    async def list_projects(case_id: str, service: ServiceDep) -> list[Project]:
        return await service.list_projects(case_id)

    @router.get(
        "/cases/{case_id}/projects/{project_id}",
        response_model=Project,
        tags=["projects"],
        summary="Get a project",
    )
    async def get_project(
        case_id: str, project_id: str, service: ServiceDep
    ) -> Project:
        return await service.get_project(case_id, project_id)

    # -- chats --------------------------------------------------------------
    @router.post(
        "/cases/{case_id}/projects/{project_id}/chats",
        response_model=Chat,
        status_code=status.HTTP_201_CREATED,
        tags=["chats"],
        summary="Create a chat",
    )
    async def create_chat(
        case_id: str, project_id: str, payload: ChatCreate, service: ServiceDep
    ) -> Chat:
        return await service.create_chat(case_id, project_id, payload)

    @router.get(
        "/cases/{case_id}/projects/{project_id}/chats",
        response_model=list[Chat],
        tags=["chats"],
        summary="List chats in a project",
    )
    async def list_chats(
        case_id: str, project_id: str, service: ServiceDep
    ) -> list[Chat]:
        return await service.list_chats(case_id, project_id)

    @router.get(
        "/cases/{case_id}/projects/{project_id}/chats/{chat_id}",
        response_model=Chat,
        tags=["chats"],
        summary="Get a chat",
    )
    async def get_chat(
        case_id: str, project_id: str, chat_id: str, service: ServiceDep
    ) -> Chat:
        return await service.get_chat(case_id, project_id, chat_id)

    # -- notes --------------------------------------------------------------
    @router.post(
        "/cases/{case_id}/projects/{project_id}/chats/{chat_id}/notes",
        response_model=NoteView,
        status_code=status.HTTP_201_CREATED,
        tags=["notes"],
        summary="Write a note (through the WS1 write path)",
    )
    async def write_note(
        case_id: str,
        project_id: str,
        chat_id: str,
        payload: NoteCreate,
        service: ServiceDep,
    ) -> NoteView:
        return await service.write_note(case_id, project_id, chat_id, payload)

    @router.get(
        "/cases/{case_id}/projects/{project_id}/chats/{chat_id}/notes",
        response_model=list[NoteView],
        tags=["notes"],
        summary="List notes in a chat",
    )
    async def list_notes(
        case_id: str, project_id: str, chat_id: str, service: ServiceDep
    ) -> list[NoteView]:
        return await service.list_notes(case_id, project_id, chat_id)

    @router.get(
        "/notes/{note_id}",
        response_model=NoteView,
        tags=["notes"],
        summary="Get a note",
    )
    async def get_note(note_id: str, service: ServiceDep) -> NoteView:
        return await service.get_note(note_id)

    @router.patch(
        "/notes/{note_id}",
        response_model=NoteView,
        tags=["notes"],
        summary="Update a note (through the WS1 write path)",
    )
    async def update_note(
        note_id: str, payload: NoteUpdate, service: ServiceDep
    ) -> NoteView:
        return await service.update_note(note_id, payload)

    @router.delete(
        "/notes/{note_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["notes"],
        summary="Delete a note",
    )
    async def delete_note(note_id: str, service: ServiceDep) -> None:
        await service.delete_note(note_id)

    @router.get(
        "/notes/{note_id}/backlinks",
        response_model=list[NoteRef],
        tags=["notes"],
        summary="List notes that link to this note",
    )
    async def get_backlinks(note_id: str, service: ServiceDep) -> list[NoteRef]:
        return await service.get_backlinks(note_id)

    # -- retrieval ----------------------------------------------------------
    @router.post(
        "/search",
        response_model=SearchResponse,
        tags=["search"],
        summary="Hybrid search (dense + BM25 + metadata pre-filter, RRF-fused)",
    )
    async def search(payload: SearchRequest, service: ServiceDep) -> SearchResponse:
        return await service.search(payload)

    # Convenience GET form for simple queries / smoke tests.
    @router.get(
        "/search",
        response_model=SearchResponse,
        tags=["search"],
        summary="Hybrid search (query-string form)",
    )
    async def search_get(
        service: ServiceDep,
        q: Annotated[str, Query(min_length=1, description="Query text.")],
        case_id: str | None = None,
        project_id: str | None = None,
        chat_id: str | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 10,
        mode: SearchMode = "hybrid",
    ) -> SearchResponse:
        return await service.search(
            SearchRequest(
                query=q,
                case_id=case_id,
                project_id=project_id,
                chat_id=chat_id,
                limit=limit,
                mode=mode,
            )
        )

    return router


# ---------------------------------------------------------------------------
# Desktop surface (docs/desktop.md §2).
#
# The Tauri desktop UI (WS7) consumes a small, unprefixed REST surface with
# slightly different shapes than the typed ``/v1`` API. Rather than fork the
# engine, we mount a second, thin router backed by the SAME ``TerraService``
# facade and adapt shapes here. Both surfaces run the same engine; ``/v1`` is
# for the SDK/server, this is what the desktop webview calls.
# ---------------------------------------------------------------------------


class DesktopNoteSummary(BaseModel):
    """List item for the desktop chat note list (docs/desktop.md §2)."""

    id: str
    type: NoteType
    title: str | None = None
    updated: datetime


class DesktopNote(BaseModel):
    """Single-note payload for the desktop viewer: frontmatter + body + provenance."""

    frontmatter: dict[str, Any]
    body: str
    provenance: Provenance


class DesktopSearchRequest(BaseModel):
    """Desktop search body: ``{query, filters: RetrievalFilter, k}``."""

    query: str = Field(..., min_length=1)
    filters: RetrievalFilter | None = None
    k: int = Field(default=20, ge=1, le=100)


class DesktopSearchResponse(BaseModel):
    """Desktop search response: ``{results: [SearchResult]}``."""

    results: list[SearchResult]


class IngestResponse(BaseModel):
    """Response for ``POST /ingest`` — the created note's id + provenance."""

    note_id: str
    file_path: str
    type: NoteType


def _to_desktop_search(req: DesktopSearchRequest) -> SearchRequest:
    """Adapt the desktop search body onto the canonical :class:`SearchRequest`."""

    f = req.filters or RetrievalFilter()
    return SearchRequest(
        query=req.query,
        case_id=f.case,
        project_id=f.project,
        chat_id=f.chat,
        tags=list(f.tags),
        note_types=list(f.note_types),
        created_after=f.created_after,
        created_before=f.created_before,
        limit=req.k,
        mode="hybrid",
    )


def build_desktop_router() -> APIRouter:
    """Construct the unprefixed desktop UI router (docs/desktop.md §2)."""

    router = APIRouter()

    # -- cases / projects / chats (names == ids on disk) --------------------
    @router.get("/cases", response_model=list[Case], tags=["desktop"])
    async def d_list_cases(service: ServiceDep) -> list[Case]:
        return await service.list_cases()

    @router.post(
        "/cases",
        response_model=Case,
        status_code=status.HTTP_201_CREATED,
        tags=["desktop"],
    )
    async def d_create_case(payload: CaseCreate, service: ServiceDep) -> Case:
        return await service.create_case(payload)

    @router.get(
        "/cases/{case}/projects", response_model=list[Project], tags=["desktop"]
    )
    async def d_list_projects(case: str, service: ServiceDep) -> list[Project]:
        return await service.list_projects(case)

    @router.post(
        "/cases/{case}/projects",
        response_model=Project,
        status_code=status.HTTP_201_CREATED,
        tags=["desktop"],
    )
    async def d_create_project(
        case: str, payload: ProjectCreate, service: ServiceDep
    ) -> Project:
        return await service.create_project(case, payload)

    @router.get(
        "/cases/{case}/projects/{project}/chats",
        response_model=list[Chat],
        tags=["desktop"],
    )
    async def d_list_chats(
        case: str, project: str, service: ServiceDep
    ) -> list[Chat]:
        return await service.list_chats(case, project)

    @router.post(
        "/cases/{case}/projects/{project}/chats",
        response_model=Chat,
        status_code=status.HTTP_201_CREATED,
        tags=["desktop"],
    )
    async def d_create_chat(
        case: str, project: str, payload: ChatCreate, service: ServiceDep
    ) -> Chat:
        return await service.create_chat(case, project, payload)

    # -- notes --------------------------------------------------------------
    @router.get(
        "/cases/{case}/projects/{project}/chats/{chat}/notes",
        response_model=list[DesktopNoteSummary],
        tags=["desktop"],
    )
    async def d_list_notes(
        case: str, project: str, chat: str, service: ServiceDep
    ) -> list[DesktopNoteSummary]:
        views = await service.list_notes(case, project, chat)
        return [
            DesktopNoteSummary(
                id=v.note.id,
                type=v.note.type,
                title=v.note.title,
                updated=v.note.updated,
            )
            for v in views
        ]

    @router.get("/notes/{note_id}", response_model=DesktopNote, tags=["desktop"])
    async def d_get_note(note_id: str, service: ServiceDep) -> DesktopNote:
        v = await service.get_note(note_id)
        return DesktopNote(
            frontmatter=v.note.frontmatter(),
            body=v.note.body,
            provenance=v.provenance,
        )

    # -- search -------------------------------------------------------------
    @router.post("/search", response_model=DesktopSearchResponse, tags=["desktop"])
    async def d_search(
        payload: DesktopSearchRequest, service: ServiceDep
    ) -> DesktopSearchResponse:
        response = await service.search(_to_desktop_search(payload))
        return DesktopSearchResponse(results=response.results)

    # -- ingest (multipart) -------------------------------------------------
    @router.post(
        "/ingest",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["desktop"],
    )
    async def d_ingest(
        service: ServiceDep,
        file: Annotated[UploadFile, File(description="The document/image to ingest.")],
        case: Annotated[str, Form()],
        project: Annotated[str, Form()],
        chat: Annotated[str, Form()],
    ) -> IngestResponse:
        data = await _read_upload_bounded(file, limit=MAX_INGEST_BYTES)
        view = await service.ingest(
            case,
            project,
            chat,
            filename=file.filename or "upload.bin",
            content_type=file.content_type,
            data=data,
        )
        return IngestResponse(
            note_id=view.note.id,
            file_path=view.provenance.file_path,
            type=view.note.type,
        )

    return router
