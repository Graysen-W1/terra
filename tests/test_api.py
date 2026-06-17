"""Tests for Terra's public API, SDK, and agent adapter (WS6).

WS6 is decoupled from WS1/WS2/WS3 via the *async* ``TerraService`` facade
Protocol. These tests supply an in-memory fake implementing that Protocol —
built on the real :mod:`terra.core.models` types and raising the real
``terra.core.interfaces`` errors — so the HTTP surface, the SDK client, and the
agent adapter are all exercised end-to-end without the rest of the engine.

When the real engine lands, the same suite validates the contract the
production wiring (``terra.api.app.build_default_service``) must satisfy.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from terra.api.adapters.agent_adapter import TOOL_DEFINITIONS, TerraMemoryAdapter
from terra.api.app import create_app
from terra.api.routes import (
    Case,
    CaseCreate,
    Chat,
    ChatCreate,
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
from terra.api.sdk import TerraClient, TerraClientError
from terra.core.interfaces import (
    ConcurrencyError,
    LockHeldError,
    NoteNotFoundError,
    StoreError,
)
from terra.core.models import (
    Note,
    NoteLocation,
    NoteType,
    Provenance,
    RetrievalChannel,
    SearchResult,
    SourceKind,
    SourceRef,
)

# ---------------------------------------------------------------------------
# In-memory fake TerraService (async test double for WS1/WS2/WS3).
# ---------------------------------------------------------------------------


class _Clock:
    """Deterministic monotonically-increasing UTC clock for stable timestamps."""

    def __init__(self) -> None:
        self._t = datetime(2026, 1, 1, tzinfo=UTC)

    def now(self) -> datetime:
        self._t += timedelta(seconds=1)
        return self._t


class InMemoryTerraService:
    """A faithful, dependency-free stand-in for the Terra engine.

    It mimics the contract WS6 relies on, using the canonical core types:
    hierarchy CRUD, note writes that compute a content hash + provenance via
    :class:`terra.core.models.Note`, backlinks, optimistic concurrency, advisory
    locking, and a simple hybrid-style search. It is *not* a real store — it
    exists to prove the API/SDK/adapter behave and to pin the engine contract.
    """

    def __init__(self) -> None:
        self._clock = _Clock()
        self.cases: dict[str, Case] = {}
        self.projects: dict[str, Project] = {}
        self.chats: dict[str, Chat] = {}
        self.notes: dict[str, tuple[Note, NoteLocation]] = {}
        self._seq = 0
        # Observability hooks used by tests to assert behaviour:
        self.write_path_calls: list[str] = []  # note ids written via the write path
        self.locked_notes: set[str] = set()  # simulate WS1 advisory locks

    def _id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq:04d}"

    # -- cases --------------------------------------------------------------
    async def create_case(self, payload: CaseCreate) -> Case:
        now = self._clock.now()
        case = Case(
            id=self._id("case"),
            name=payload.name,
            description=payload.description,
            created=now,
            updated=now,
            metadata=payload.metadata,
        )
        self.cases[case.id] = case
        return case

    async def list_cases(self) -> list[Case]:
        return list(self.cases.values())

    async def get_case(self, case_id: str) -> Case:
        if case_id not in self.cases:
            raise ResourceNotFoundError(f"Case {case_id!r} not found.")
        return self.cases[case_id]

    async def delete_case(self, case_id: str) -> None:
        if case_id not in self.cases:
            raise ResourceNotFoundError(f"Case {case_id!r} not found.")
        del self.cases[case_id]

    # -- projects -----------------------------------------------------------
    async def create_project(self, case_id: str, payload: ProjectCreate) -> Project:
        await self.get_case(case_id)  # validates existence
        now = self._clock.now()
        project = Project(
            id=self._id("proj"),
            case_id=case_id,
            name=payload.name,
            description=payload.description,
            created=now,
            updated=now,
            metadata=payload.metadata,
        )
        self.projects[project.id] = project
        return project

    async def list_projects(self, case_id: str) -> list[Project]:
        await self.get_case(case_id)
        return [p for p in self.projects.values() if p.case_id == case_id]

    async def get_project(self, case_id: str, project_id: str) -> Project:
        project = self.projects.get(project_id)
        if project is None or project.case_id != case_id:
            raise ResourceNotFoundError(
                f"Project {project_id!r} not found in case {case_id!r}."
            )
        return project

    # -- chats --------------------------------------------------------------
    async def create_chat(
        self, case_id: str, project_id: str, payload: ChatCreate
    ) -> Chat:
        await self.get_project(case_id, project_id)
        now = self._clock.now()
        chat = Chat(
            id=self._id("chat"),
            case_id=case_id,
            project_id=project_id,
            name=payload.name,
            description=payload.description,
            created=now,
            updated=now,
            metadata=payload.metadata,
        )
        self.chats[chat.id] = chat
        return chat

    async def list_chats(self, case_id: str, project_id: str) -> list[Chat]:
        await self.get_project(case_id, project_id)
        return [
            c
            for c in self.chats.values()
            if c.case_id == case_id and c.project_id == project_id
        ]

    async def get_chat(self, case_id: str, project_id: str, chat_id: str) -> Chat:
        chat = self.chats.get(chat_id)
        if chat is None or chat.case_id != case_id or chat.project_id != project_id:
            raise ResourceNotFoundError(f"Chat {chat_id!r} not found.")
        return chat

    # -- notes --------------------------------------------------------------
    @staticmethod
    def _provenance(note: Note, location: NoteLocation) -> Provenance:
        return Provenance(
            note_id=note.id,
            file_path=location.relpath,
            git_rev=None,
            heading_breadcrumb=_first_heading(note.body),
        )

    def _view(self, note: Note, location: NoteLocation) -> NoteView:
        return NoteView(
            note=note,
            location=location,
            provenance=self._provenance(note, location),
        )

    async def write_note(
        self, case_id: str, project_id: str, chat_id: str, payload: NoteCreate
    ) -> NoteView:
        await self.get_chat(case_id, project_id, chat_id)
        note = Note.create(
            body=payload.body,
            type=payload.type,
            tags=payload.tags,
            links=payload.links,
            source_refs=payload.source_refs,
            title=payload.title,
            id=payload.id,
            now=self._clock.now(),
        )
        if note.id in self.locked_notes:
            raise LockHeldError(f"Note {note.id!r} is locked by another writer.")
        location = NoteLocation(
            case=case_id,
            project=project_id,
            chat=chat_id,
            note_id=note.id,
            is_memory=payload.memory,
        )
        self.notes[note.id] = (note, location)
        self.write_path_calls.append(note.id)  # records "write went through WS1"
        return self._view(note, location)

    async def list_notes(
        self, case_id: str, project_id: str, chat_id: str
    ) -> list[NoteView]:
        await self.get_chat(case_id, project_id, chat_id)
        return [
            self._view(note, loc)
            for note, loc in self.notes.values()
            if loc.case == case_id and loc.project == project_id and loc.chat == chat_id
        ]

    async def get_note(self, note_id: str) -> NoteView:
        if note_id not in self.notes:
            raise NoteNotFoundError(f"Note {note_id!r} not found.")
        note, loc = self.notes[note_id]
        return self._view(note, loc)

    async def update_note(self, note_id: str, payload: NoteUpdate) -> NoteView:
        if note_id not in self.notes:
            raise NoteNotFoundError(f"Note {note_id!r} not found.")
        if note_id in self.locked_notes:
            raise LockHeldError(f"Note {note_id!r} is locked by another writer.")
        note, loc = self.notes[note_id]
        if (
            payload.expected_content_hash is not None
            and payload.expected_content_hash != note.content_hash
        ):
            raise ConcurrencyError(
                "Stale content hash; note was modified by another writer."
            )
        updates: dict[str, object] = {}
        for field in ("title", "tags", "links", "source_refs"):
            value = getattr(payload, field)
            if value is not None:
                updates[field] = value
        if updates:
            note = note.model_copy(update=updates)
        if payload.body is not None:
            note = note.with_body(payload.body, now=self._clock.now())
        self.notes[note_id] = (note, loc)
        self.write_path_calls.append(note_id)
        return self._view(note, loc)

    async def delete_note(self, note_id: str) -> None:
        if note_id not in self.notes:
            raise NoteNotFoundError(f"Note {note_id!r} not found.")
        del self.notes[note_id]

    async def get_backlinks(self, note_id: str) -> list[NoteRef]:
        if note_id not in self.notes:
            raise NoteNotFoundError(f"Note {note_id!r} not found.")
        return [
            NoteRef(id=note.id, title=note.title, file_path=loc.relpath)
            for note, loc in self.notes.values()
            if note_id in note.links
        ]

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
        digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        asset_path = f"cases/{case_id}/projects/{project_id}/chats/{chat_id}/assets/{filename}"
        # A document note: extracted text + a SourceRef pinning the preserved binary.
        note = Note.create(
            body=f"# {filename}\n\nExtracted text from {filename} ({len(data)} bytes).",
            type=NoteType.document,
            title=filename,
            source_refs=[
                SourceRef(path=asset_path, kind=SourceKind.file, content_hash=digest)
            ],
            now=self._clock.now(),
        )
        location = NoteLocation(
            case=case_id, project=project_id, chat=chat_id, note_id=note.id
        )
        self.notes[note.id] = (note, location)
        self.write_path_calls.append(note.id)
        return self._view(note, location)

    # -- retrieval (simple lexical stand-in for the WS3 hybrid pipeline) -----
    async def search(self, request: SearchRequest) -> SearchResponse:
        terms = set(_tokens(request.query))
        f = request.to_filter()
        results: list[SearchResult] = []
        for note, loc in self.notes.values():
            if f.case and loc.case != f.case:
                continue
            if f.project and loc.project != f.project:
                continue
            if f.chat and loc.chat != f.chat:
                continue
            if f.tags and not set(f.tags).issubset(set(note.tags)):
                continue
            if f.note_types and note.type not in f.note_types:
                continue
            if f.created_after and note.created < f.created_after:
                continue
            if f.created_before and note.created > f.created_before:
                continue
            body_tokens = _tokens(f"{note.title or ''} {note.body}")
            overlap = sum(1 for t in body_tokens if t in terms)
            if overlap == 0:
                continue
            score = round(overlap / max(len(terms), 1), 6)
            channels = (
                [RetrievalChannel.dense, RetrievalChannel.keyword]
                if request.mode == "hybrid"
                else [RetrievalChannel(request.mode)]
            )
            results.append(
                SearchResult(
                    note_id=note.id,
                    score=score,
                    provenance=self._provenance(note, loc),
                    snippet=_snippet(note.body, terms),
                    matched_channels=channels,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        results = results[: request.limit]
        return SearchResponse(
            query=request.query, mode=request.mode, results=results, total=len(results)
        )


# ---------------------------------------------------------------------------
# Helpers shared by the fake service.
# ---------------------------------------------------------------------------


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _first_heading(body: str) -> list[str]:
    for line in body.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line.strip())
        if m:
            return [m.group(2).strip()]
    return []


def _snippet(body: str, terms: set[str], width: int = 160) -> str:
    for line in body.splitlines():
        if any(t in _tokens(line) for t in terms):
            return line.strip()[:width]
    return body.strip()[:width]


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


@pytest.fixture
def service() -> InMemoryTerraService:
    return InMemoryTerraService()


@pytest.fixture
def app(service: InMemoryTerraService):
    return create_app(service)


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


@pytest.fixture
def sdk(client: TestClient):
    """A TerraClient driving the ASGI app in-process via Starlette's TestClient."""

    return TerraClient(http_client=client)


def _make_chat(c: TerraClient) -> tuple[str, str, str]:
    case = c.create_case("Acme v. Initech")
    project = c.create_project(case.id, "Discovery")
    chat = c.create_chat(case.id, project.id, "Deposition prep")
    return case.id, project.id, chat.id


# ---------------------------------------------------------------------------
# Health / meta.
# ---------------------------------------------------------------------------


def test_healthz_reports_ready(client: TestClient) -> None:
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service_ready"] is True


def test_healthz_degraded_without_service() -> None:
    resp = TestClient(create_app(None)).get("/healthz")
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["service_ready"] is False


def test_missing_service_returns_503() -> None:
    resp = TestClient(create_app(None)).get("/v1/cases")
    assert resp.status_code == 503
    assert resp.json()["code"] == "service_unavailable"


# ---------------------------------------------------------------------------
# Hierarchy CRUD (HTTP layer).
# ---------------------------------------------------------------------------


def test_case_crud(client: TestClient) -> None:
    created = client.post("/v1/cases", json={"name": "Matter A"})
    assert created.status_code == 201
    case_id = created.json()["id"]

    assert client.get("/v1/cases").json()[0]["id"] == case_id
    assert client.get(f"/v1/cases/{case_id}").json()["name"] == "Matter A"

    assert client.delete(f"/v1/cases/{case_id}").status_code == 204
    assert client.get(f"/v1/cases/{case_id}").status_code == 404


def test_get_unknown_case_returns_404_envelope(client: TestClient) -> None:
    resp = client.get("/v1/cases/does-not-exist")
    assert resp.status_code == 404
    body = resp.json()
    assert body["code"] == "not_found"
    assert "not found" in body["message"].lower()


def test_project_and_chat_creation(client: TestClient) -> None:
    case_id = client.post("/v1/cases", json={"name": "C"}).json()["id"]
    project_id = client.post(
        f"/v1/cases/{case_id}/projects", json={"name": "P"}
    ).json()["id"]
    chat = client.post(
        f"/v1/cases/{case_id}/projects/{project_id}/chats", json={"name": "Ch"}
    )
    assert chat.status_code == 201
    assert chat.json()["project_id"] == project_id


def test_project_under_missing_case_is_404(client: TestClient) -> None:
    resp = client.post("/v1/cases/nope/projects", json={"name": "P"})
    assert resp.status_code == 404


def test_validation_error_uses_uniform_envelope(client: TestClient) -> None:
    resp = client.post("/v1/cases", json={"name": ""})  # min_length=1
    assert resp.status_code == 422
    body = resp.json()
    assert body["code"] == "invalid_request"
    assert "errors" in body["details"]


# ---------------------------------------------------------------------------
# Notes: write path, provenance, backlinks, concurrency.
# ---------------------------------------------------------------------------


def _chat_scope(client: TestClient) -> tuple[str, str, str]:
    case_id = client.post("/v1/cases", json={"name": "C"}).json()["id"]
    project_id = client.post(
        f"/v1/cases/{case_id}/projects", json={"name": "P"}
    ).json()["id"]
    chat_id = client.post(
        f"/v1/cases/{case_id}/projects/{project_id}/chats", json={"name": "Ch"}
    ).json()["id"]
    return case_id, project_id, chat_id


def _notes_url(scope: tuple[str, str, str]) -> str:
    case_id, project_id, chat_id = scope
    return f"/v1/cases/{case_id}/projects/{project_id}/chats/{chat_id}/notes"


def test_note_write_goes_through_write_path(
    client: TestClient, service: InMemoryTerraService
) -> None:
    scope = _chat_scope(client)
    resp = client.post(
        _notes_url(scope),
        json={"body": "# Title\nThe witness confirmed the email.", "tags": ["x"]},
    )
    assert resp.status_code == 201
    view = resp.json()
    note_id = view["note"]["id"]
    # The mutation was recorded as having passed through the write path.
    assert service.write_path_calls == [note_id]
    # Provenance is present and traceable to the markdown file.
    assert view["provenance"]["file_path"].endswith(f"{note_id}.md")
    assert view["provenance"]["heading_breadcrumb"] == ["Title"]
    # content_hash uses the canonical core scheme.
    assert view["note"]["content_hash"].startswith("sha256:")
    # location maps to the cases/projects/chats hierarchy.
    assert view["location"]["case"] == scope[0]


def test_backlinks_resolve(client: TestClient) -> None:
    scope = _chat_scope(client)
    base = _notes_url(scope)
    target = client.post(base, json={"body": "target note"}).json()
    target_id = target["note"]["id"]
    source = client.post(
        base, json={"body": "links out", "links": [target_id]}
    ).json()

    backlinks = client.get(f"/v1/notes/{target_id}/backlinks").json()
    assert [b["id"] for b in backlinks] == [source["note"]["id"]]


def test_update_with_stale_hash_conflicts(client: TestClient) -> None:
    scope = _chat_scope(client)
    note = client.post(_notes_url(scope), json={"body": "v1"}).json()
    resp = client.patch(
        f"/v1/notes/{note['note']['id']}",
        json={"body": "v2", "expected_content_hash": "sha256:deadbeef"},
    )
    assert resp.status_code == 409
    assert resp.json()["code"] == "conflict"


def test_locked_note_returns_423(
    client: TestClient, service: InMemoryTerraService
) -> None:
    scope = _chat_scope(client)
    note = client.post(_notes_url(scope), json={"body": "v1"}).json()
    note_id = note["note"]["id"]

    service.locked_notes.add(note_id)  # simulate WS1 advisory lock held
    resp = client.patch(f"/v1/notes/{note_id}", json={"body": "v2"})
    assert resp.status_code == 423
    assert resp.json()["code"] == "note_locked"


def test_get_unknown_note_returns_404(client: TestClient) -> None:
    resp = client.get("/v1/notes/missing")
    assert resp.status_code == 404
    assert resp.json()["code"] == "not_found"


# ---------------------------------------------------------------------------
# Search.
# ---------------------------------------------------------------------------


def test_search_returns_ranked_results_with_provenance(client: TestClient) -> None:
    scope = _chat_scope(client)
    base = _notes_url(scope)
    client.post(base, json={"body": "the email was sent on tuesday"})
    client.post(base, json={"body": "unrelated content about invoices"})

    resp = client.post("/v1/search", json={"query": "when was the email sent"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["results"], "expected at least one result"
    top = body["results"][0]
    assert "email" in top["snippet"]
    assert top["provenance"]["file_path"]
    assert set(top["matched_channels"]) == {"dense", "keyword"}  # hybrid default


def test_search_metadata_prefilter_scopes_results(client: TestClient) -> None:
    # Two cases; a query restricted to one must not see the other's notes.
    a = _chat_scope(client)
    b = _chat_scope(client)
    client.post(_notes_url(a), json={"body": "shared keyword alpha"})
    client.post(_notes_url(b), json={"body": "shared keyword alpha"})

    resp = client.post("/v1/search", json={"query": "alpha", "case_id": a[0]}).json()
    # Provenance file paths all sit under case A.
    assert resp["results"]
    assert all(f"cases/{a[0]}/" in r["provenance"]["file_path"] for r in resp["results"])


# ---------------------------------------------------------------------------
# SDK (over in-process ASGI transport).
# ---------------------------------------------------------------------------


def test_sdk_full_round_trip(sdk: TerraClient) -> None:
    case = sdk.create_case("Acme v. Initech", description="primary matter")
    assert isinstance(case, Case)
    project = sdk.create_project(case.id, "Discovery")
    chat = sdk.create_chat(case.id, project.id, "Deposition prep")

    view = sdk.write_note(
        case.id,
        project.id,
        chat.id,
        body="The witness confirmed the email was sent.",
        tags=["deposition"],
    )
    assert isinstance(view, NoteView)
    assert isinstance(view.note, Note)

    fetched = sdk.get_note(view.note.id)
    assert fetched.note.id == view.note.id

    results = sdk.search("email sent", case_id=case.id)
    assert isinstance(results, SearchResponse)
    assert results.results[0].note_id == view.note.id


def test_sdk_raises_typed_error(sdk: TerraClient) -> None:
    with pytest.raises(TerraClientError) as excinfo:
        sdk.get_case("missing")
    assert excinfo.value.status_code == 404
    assert excinfo.value.code == "not_found"


def test_sdk_partial_update_only_sends_set_fields(sdk: TerraClient) -> None:
    case_id, project_id, chat_id = _make_chat(sdk)
    view = sdk.write_note(case_id, project_id, chat_id, body="v1", tags=["keep"])
    updated = sdk.update_note(view.note.id, title="new title")
    assert updated.note.title == "new title"
    assert updated.note.tags == ["keep"]  # untouched because not sent
    assert updated.note.body.strip() == "v1"  # core normalizes a trailing newline


def test_sdk_note_type_enum_round_trips(sdk: TerraClient) -> None:
    case_id, project_id, chat_id = _make_chat(sdk)
    view = sdk.write_note(
        case_id, project_id, chat_id, body="a decision", type=NoteType.decision
    )
    assert view.note.type == NoteType.decision


# ---------------------------------------------------------------------------
# Agent adapter.
# ---------------------------------------------------------------------------


def test_adapter_remember_and_recall_context(sdk: TerraClient) -> None:
    case_id, project_id, chat_id = _make_chat(sdk)
    memory = TerraMemoryAdapter(
        sdk, case_id=case_id, project_id=project_id, chat_id=chat_id
    )

    view = memory.remember("The contract was signed on 2024-03-02.", tags=["contract"])
    assert view.note.type == NoteType.memory

    context = memory.recall_context("when was the contract signed")
    assert "2024-03-02" in context
    assert "source:" in context  # provenance carried into the context block
    assert view.note.id in context


def test_adapter_dispatch_routes_tool_calls(sdk: TerraClient) -> None:
    case_id, project_id, chat_id = _make_chat(sdk)
    memory = TerraMemoryAdapter(
        sdk, case_id=case_id, project_id=project_id, chat_id=chat_id
    )

    saved = memory.dispatch(
        "terra_remember", {"body": "Key fact: invoice 42 is disputed."}
    )
    assert "Saved memory" in saved["content"]

    recalled = memory.dispatch("terra_recall", {"query": "invoice disputed"})
    assert "invoice" in recalled["content"].lower()

    note_id = saved["data"]["note"]["id"]
    got = memory.dispatch("terra_get_note", {"note_id": note_id})
    assert "invoice 42" in got["content"]


def test_memory_note_routes_to_memory_folder(client: TestClient) -> None:
    scope = _chat_scope(client)
    resp = client.post(_notes_url(scope), json={"body": "distilled fact", "memory": True})
    assert resp.status_code == 201
    view = resp.json()
    assert view["location"]["is_memory"] is True
    assert "/memory/" in view["provenance"]["file_path"]


def test_adapter_remember_writes_memory_note(sdk: TerraClient) -> None:
    case_id, project_id, chat_id = _make_chat(sdk)
    memory = TerraMemoryAdapter(
        sdk, case_id=case_id, project_id=project_id, chat_id=chat_id
    )
    view = memory.remember("a distilled memory")
    # The adapter persists distilled memories into the chat's memory/ folder.
    assert view.location.is_memory is True
    assert "/memory/" in view.provenance.file_path


def test_adapter_handoff_tags_note(sdk: TerraClient) -> None:
    case_id, project_id, chat_id = _make_chat(sdk)
    memory = TerraMemoryAdapter(
        sdk, case_id=case_id, project_id=project_id, chat_id=chat_id
    )
    view = memory.handoff("Next agent: verify the signature date.")
    assert "handoff" in view.note.tags
    assert view.note.type == NoteType.summary


def test_adapter_unknown_tool_raises(sdk: TerraClient) -> None:
    memory = TerraMemoryAdapter(sdk, case_id="c", project_id="p", chat_id="ch")
    with pytest.raises(ValueError, match="Unknown Terra tool"):
        memory.dispatch("not_a_tool", {})


def test_tool_spec_shapes() -> None:
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert names == {"terra_remember", "terra_recall", "terra_get_note"}

    anthropic_tools = TerraMemoryAdapter.as_anthropic_tools()
    assert all("input_schema" in t for t in anthropic_tools)

    openai_tools = TerraMemoryAdapter.as_openai_tools()
    assert all(t["type"] == "function" for t in openai_tools)
    assert all("parameters" in t["function"] for t in openai_tools)


# ---------------------------------------------------------------------------
# Desktop surface (docs/desktop.md §2): unprefixed routes + shapes.
# ---------------------------------------------------------------------------


def _desktop_chat(client: TestClient) -> tuple[str, str, str]:
    case = client.post("/cases", json={"name": "C"}).json()
    project = client.post(f"/cases/{case['id']}/projects", json={"name": "P"}).json()
    chat = client.post(
        f"/cases/{case['id']}/projects/{project['id']}/chats", json={"name": "Ch"}
    ).json()
    return case["id"], project["id"], chat["id"]


def test_desktop_health_shape(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "version" in body
    assert set(body) == {"status", "version"}  # exactly the documented shape


def test_desktop_cases_projects_chats(client: TestClient) -> None:
    case = client.post("/cases", json={"name": "Matter"})
    assert case.status_code == 201
    assert case.json()["name"] == "Matter"
    cid = case.json()["id"]
    assert client.get("/cases").json()[0]["name"] == "Matter"

    proj = client.post(f"/cases/{cid}/projects", json={"name": "Disco"})
    pid = proj.json()["id"]
    assert client.get(f"/cases/{cid}/projects").json()[0]["name"] == "Disco"

    chat = client.post(f"/cases/{cid}/projects/{pid}/chats", json={"name": "Prep"})
    assert chat.json()["name"] == "Prep"
    assert client.get(f"/cases/{cid}/projects/{pid}/chats").json()[0]["name"] == "Prep"


def test_desktop_note_summary_and_detail_shapes(client: TestClient) -> None:
    cid, pid, chid = _desktop_chat(client)
    # Write via the /v1 surface, read via the desktop surface (same engine).
    written = client.post(
        f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes",
        json={"body": "# H\nhello", "title": "T"},
    ).json()
    note_id = written["note"]["id"]

    summaries = client.get(f"/cases/{cid}/projects/{pid}/chats/{chid}/notes").json()
    assert set(summaries[0]) == {"id", "type", "title", "updated"}

    detail = client.get(f"/notes/{note_id}").json()
    assert set(detail) == {"frontmatter", "body", "provenance"}
    assert detail["body"].strip() == "# H\nhello"  # core normalizes a trailing newline
    assert detail["frontmatter"]["id"] == note_id
    assert detail["provenance"]["file_path"].endswith(f"{note_id}.md")


def test_desktop_search_filters_and_k(client: TestClient) -> None:
    cid, pid, chid = _desktop_chat(client)
    base = f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes"
    client.post(base, json={"body": "the deposition transcript mentions alpha"})

    resp = client.post(
        "/search",
        json={"query": "alpha deposition", "filters": {"case": cid}, "k": 5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"results"}
    assert body["results"]
    assert set(body["results"][0]) >= {
        "note_id",
        "score",
        "snippet",
        "provenance",
        "matched_channels",
    }


def test_desktop_ingest_multipart(
    client: TestClient, service: InMemoryTerraService
) -> None:
    cid, pid, chid = _desktop_chat(client)
    resp = client.post(
        "/ingest",
        files={"file": ("contract.pdf", b"%PDF-1.7 fake bytes", "application/pdf")},
        data={"case": cid, "project": pid, "chat": chid},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["note_id"] in service.notes
    assert body["type"] == "document"
    # The note preserves a SourceRef to the original binary under assets/.
    note, _loc = service.notes[body["note_id"]]
    assert note.source_refs[0].path.endswith("assets/contract.pdf")
    assert note.source_refs[0].content_hash.startswith("sha256:")


# ---------------------------------------------------------------------------
# CORS + per-launch bearer token (desktop hardening).
# ---------------------------------------------------------------------------


def test_cors_allows_tauri_origin(client: TestClient) -> None:
    resp = client.get("/health", headers={"Origin": "tauri://localhost"})
    assert resp.headers.get("access-control-allow-origin") == "tauri://localhost"


def test_bearer_token_enforced_when_configured(
    service: InMemoryTerraService,
) -> None:
    app = create_app(service, auth_token="s3cret")
    client = TestClient(app)

    # /health is exempt so the splash can poll readiness.
    assert client.get("/health").status_code == 200

    # Engine routes require the token.
    assert client.get("/cases").status_code == 401
    assert client.get("/v1/cases").status_code == 401
    assert client.get("/cases", headers={"Authorization": "Bearer wrong"}).status_code == 401

    ok = client.get("/cases", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200


def test_no_token_means_open(client: TestClient) -> None:
    # Default (no token configured) leaves the loopback engine open (single-user v0).
    assert client.get("/cases").status_code == 200


# ---------------------------------------------------------------------------
# 5xx hardening: never leak internal detail in the response body.
# ---------------------------------------------------------------------------


class _StoreErrorService(InMemoryTerraService):
    async def get_case(self, case_id: str) -> Case:
        raise StoreError("connection to postgres://app:s3cret@db.internal/terra failed")


class _UnexpectedErrorService(InMemoryTerraService):
    async def list_cases(self) -> list[Case]:
        raise ValueError("bug touching /Users/secret/private/path")


def test_store_error_returns_generic_503_without_leak() -> None:
    client = TestClient(create_app(_StoreErrorService()), raise_server_exceptions=False)
    resp = client.get("/v1/cases/x")
    assert resp.status_code == 503
    body = resp.json()
    assert body["code"] == "store_error"
    # The internal DSN / secret must not reach the client.
    assert "s3cret" not in body["message"]
    assert "postgres" not in body["message"]
    assert body["message"] == "An internal engine error occurred; see server logs."


def test_unexpected_exception_returns_generic_500_without_leak() -> None:
    client = TestClient(
        create_app(_UnexpectedErrorService()), raise_server_exceptions=False
    )
    resp = client.get("/v1/cases")
    assert resp.status_code == 500
    body = resp.json()
    assert body["code"] == "internal_error"
    assert "secret" not in body["message"]
