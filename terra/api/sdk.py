"""Python SDK client for the Terra API (WS6).

A thin, typed, synchronous client over the HTTP surface defined in
:mod:`terra.api.routes`. It returns the same pydantic DTOs the API uses —
reusing the canonical :mod:`terra.core.models` types — so callers get
end-to-end typing and provenance without re-modelling anything.

Example::

    from terra.api.sdk import TerraClient

    with TerraClient("http://localhost:8000") as terra:
        case = terra.create_case("Acme v. Initech")
        project = terra.create_project(case.id, "Discovery")
        chat = terra.create_chat(case.id, project.id, "Deposition prep")
        view = terra.write_note(
            case.id, project.id, chat.id,
            body="Witness confirmed the email was sent on 2024-03-02.",
            tags=["deposition", "email"],
        )
        print(view.note.id, view.provenance.file_path)
        results = terra.search("when was the email sent", case_id=case.id)
        for hit in results.results:
            print(hit.score, hit.provenance.file_path, hit.snippet)

For tests, inject an in-process HTTP client bound to the ASGI app (Starlette's
``TestClient`` is an ``httpx.Client`` subclass that drives the async app
synchronously)::

    from fastapi.testclient import TestClient
    from terra.api.app import create_app

    http = TestClient(create_app(my_service))
    client = TerraClient(http_client=http)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, cast

import httpx

from terra.api.routes import (
    Case,
    CaseCreate,
    Chat,
    ChatCreate,
    ErrorResponse,
    NoteCreate,
    NoteRef,
    NoteUpdate,
    NoteView,
    Project,
    ProjectCreate,
    SearchMode,
    SearchRequest,
    SearchResponse,
)
from terra.core.models import NoteType, SourceRef

__all__ = ["TerraClient", "TerraClientError"]


class TerraClientError(Exception):
    """Raised when the API returns a non-2xx response.

    Attributes:
        status_code: HTTP status code returned by the server.
        code: Stable machine-readable error code from the error envelope.
        message: Human-readable error message.
        details: Optional structured context from the error envelope.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{status_code} {code}] {message}")
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}


class TerraClient:
    """Synchronous, typed client for the Terra API.

    Args:
        base_url: Base URL of the Terra server (e.g. ``http://localhost:8000``).
            Required unless ``http_client`` is supplied.
        api_prefix: Version prefix the routes are mounted under.
        http_client: A pre-built ``httpx.Client`` (or compatible, e.g.
            ``fastapi.testclient.TestClient``) to use directly. Useful for tests
            and for callers who need custom transport/auth. When supplied,
            ``base_url``/``transport``/``timeout``/``headers`` are ignored.
        transport: Optional ``httpx`` transport for the internally-built client.
        timeout: Per-request timeout in seconds.
        headers: Extra headers to send with every request (e.g. an auth token).
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_prefix: str = "/v1",
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._prefix = api_prefix.rstrip("/")
        self._owns_client = http_client is None
        if http_client is not None:
            self._client = http_client
        else:
            if base_url is None:
                raise ValueError("Either base_url or http_client must be provided.")
            self._client = httpx.Client(
                base_url=base_url.rstrip("/"),
                transport=transport,
                timeout=timeout,
                headers=headers or {},
            )

    # -- lifecycle ----------------------------------------------------------
    def close(self) -> None:
        """Close the underlying HTTP connection pool (only if we created it)."""

        if self._owns_client:
            self._client.close()

    def __enter__(self) -> TerraClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- internals ----------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any | None = None,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        response = self._client.request(
            method, f"{self._prefix}{path}", json=json, params=params
        )
        if response.status_code >= 400:
            self._raise_for_error(response)
        return response

    @staticmethod
    def _raise_for_error(response: httpx.Response) -> None:
        try:
            envelope = ErrorResponse.model_validate(response.json())
        except (ValueError, KeyError):
            # Non-JSON or unexpected error body — surface the raw text.
            raise TerraClientError(
                response.status_code,
                "http_error",
                response.text or response.reason_phrase,
            ) from None
        raise TerraClientError(
            response.status_code, envelope.code, envelope.message, envelope.details
        )

    @staticmethod
    def _dump(model: Any) -> Any:
        """JSON-serialise a pydantic model (datetimes -> ISO strings)."""

        return model.model_dump(mode="json")

    # -- cases --------------------------------------------------------------
    def create_case(
        self,
        name: str,
        *,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Case:
        body = CaseCreate(name=name, description=description, metadata=metadata or {})
        resp = self._request("POST", "/cases", json=self._dump(body))
        return Case.model_validate(resp.json())

    def list_cases(self) -> list[Case]:
        resp = self._request("GET", "/cases")
        return [Case.model_validate(item) for item in resp.json()]

    def get_case(self, case_id: str) -> Case:
        resp = self._request("GET", f"/cases/{case_id}")
        return Case.model_validate(resp.json())

    def delete_case(self, case_id: str) -> None:
        self._request("DELETE", f"/cases/{case_id}")

    # -- projects -----------------------------------------------------------
    def create_project(
        self,
        case_id: str,
        name: str,
        *,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Project:
        body = ProjectCreate(name=name, description=description, metadata=metadata or {})
        resp = self._request(
            "POST", f"/cases/{case_id}/projects", json=self._dump(body)
        )
        return Project.model_validate(resp.json())

    def list_projects(self, case_id: str) -> list[Project]:
        resp = self._request("GET", f"/cases/{case_id}/projects")
        return [Project.model_validate(item) for item in resp.json()]

    def get_project(self, case_id: str, project_id: str) -> Project:
        resp = self._request("GET", f"/cases/{case_id}/projects/{project_id}")
        return Project.model_validate(resp.json())

    # -- chats --------------------------------------------------------------
    def create_chat(
        self,
        case_id: str,
        project_id: str,
        name: str,
        *,
        description: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Chat:
        body = ChatCreate(name=name, description=description, metadata=metadata or {})
        resp = self._request(
            "POST",
            f"/cases/{case_id}/projects/{project_id}/chats",
            json=self._dump(body),
        )
        return Chat.model_validate(resp.json())

    def list_chats(self, case_id: str, project_id: str) -> list[Chat]:
        resp = self._request("GET", f"/cases/{case_id}/projects/{project_id}/chats")
        return [Chat.model_validate(item) for item in resp.json()]

    def get_chat(self, case_id: str, project_id: str, chat_id: str) -> Chat:
        resp = self._request(
            "GET", f"/cases/{case_id}/projects/{project_id}/chats/{chat_id}"
        )
        return Chat.model_validate(resp.json())

    # -- notes --------------------------------------------------------------
    def write_note(
        self,
        case_id: str,
        project_id: str,
        chat_id: str,
        *,
        body: str,
        type: NoteType | str = NoteType.note,
        title: str | None = None,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        source_refs: list[SourceRef] | None = None,
        note_id: str | None = None,
        memory: bool = False,
    ) -> NoteView:
        payload = NoteCreate(
            id=note_id,
            type=NoteType(type),
            title=title,
            body=body,
            tags=tags or [],
            links=links or [],
            source_refs=source_refs or [],
            memory=memory,
        )
        resp = self._request(
            "POST",
            f"/cases/{case_id}/projects/{project_id}/chats/{chat_id}/notes",
            json=self._dump(payload),
        )
        return NoteView.model_validate(resp.json())

    def list_notes(
        self, case_id: str, project_id: str, chat_id: str
    ) -> list[NoteView]:
        resp = self._request(
            "GET", f"/cases/{case_id}/projects/{project_id}/chats/{chat_id}/notes"
        )
        return [NoteView.model_validate(item) for item in resp.json()]

    def get_note(self, note_id: str) -> NoteView:
        resp = self._request("GET", f"/notes/{note_id}")
        return NoteView.model_validate(resp.json())

    def update_note(
        self,
        note_id: str,
        *,
        title: str | None = None,
        body: str | None = None,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        source_refs: list[SourceRef] | None = None,
        expected_content_hash: str | None = None,
    ) -> NoteView:
        payload = NoteUpdate(
            title=title,
            body=body,
            tags=tags,
            links=links,
            source_refs=source_refs,
            expected_content_hash=expected_content_hash,
        )
        # exclude_unset so a partial update only sends the fields the caller set.
        resp = self._request(
            "PATCH",
            f"/notes/{note_id}",
            json=payload.model_dump(mode="json", exclude_unset=True),
        )
        return NoteView.model_validate(resp.json())

    def delete_note(self, note_id: str) -> None:
        self._request("DELETE", f"/notes/{note_id}")

    def get_backlinks(self, note_id: str) -> list[NoteRef]:
        resp = self._request("GET", f"/notes/{note_id}/backlinks")
        return [NoteRef.model_validate(item) for item in resp.json()]

    # -- retrieval ----------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        case_id: str | None = None,
        project_id: str | None = None,
        chat_id: str | None = None,
        tags: list[str] | None = None,
        note_types: list[NoteType] | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 10,
        mode: SearchMode = "hybrid",
    ) -> SearchResponse:
        request = SearchRequest(
            query=query,
            case_id=case_id,
            project_id=project_id,
            chat_id=chat_id,
            tags=tags or [],
            note_types=note_types or [],
            created_after=date_from,
            created_before=date_to,
            limit=limit,
            mode=mode,
        )
        resp = self._request("POST", "/search", json=self._dump(request))
        return SearchResponse.model_validate(resp.json())

    # -- meta ---------------------------------------------------------------
    def health(self) -> dict[str, Any]:
        resp = self._client.get("/healthz")
        return cast(dict[str, Any], resp.json())
