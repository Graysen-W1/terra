# Terra API & SDK (WS6)

This page documents Terra's **public boundary**: the HTTP API, the Python SDK,
and the model-agnostic agent integration adapter. It is written to be readable
without having read the rest of the codebase.

> **One rule above all:** every store mutation goes through this layer's
> service, which routes note writes through the **WS1 write path only**. Agents
> never write the markdown / relational / vector stores directly. That is what
> keeps the three tiers consistent and every memory git-auditable.

---

## 1. Where WS6 sits

```
            ┌─────────────────────────────────────────────┐
   agent →  │  terra.api  (WS6)                            │
 (Claude,   │  ┌────────────┐  ┌──────────┐  ┌──────────┐  │
  CrewAI,   │  │ FastAPI    │  │ Python   │  │ agent    │  │
  local)    │  │ app+routes │  │ SDK      │  │ adapter  │  │
            │  └─────┬──────┘  └────┬─────┘  └────┬─────┘  │
            │        │   TerraService (facade)    │        │
            └────────┼─────────────┼──────────────┼────────┘
                     ▼             ▼              ▼
        WS1 write path · WS2 traversal/layout · WS3 hybrid retrieval
                     ▼             ▼              ▼
        markdown (truth) · relational (ops) · vector (index)
```

WS6 depends on the engine **only** through a single narrow async facade,
`TerraService` (defined in `terra/api/routes.py`). This is deliberate:

- It decouples the public API from WS1/WS2/WS3 internals, so the HTTP contract
  stays stable as the engine evolves.
- It makes the whole surface testable in isolation (the test suite injects an
  in-memory fake; see `tests/test_api.py`).
- Production wires the real engine onto the same facade in
  `terra.api.app.build_default_service()` — the single integration seam.

All wire models **reuse the canonical core types** from `terra.core.models`
(`Note`, `Provenance`, `SourceRef`, `NoteType`, `RetrievalFilter`,
`SearchResult`, `NoteLocation`) so the API never drifts from the engine.

---

## 2. Running the server

```bash
# Production-style: the factory wires the real engine if available, else serves
# the surface in a "degraded" mode (engine routes return 503) so it stays
# inspectable before the backends are wired.
uvicorn --factory terra.api.app:get_asgi_app --host 0.0.0.0 --port 8000
```

Programmatic construction (e.g. embedding the app, or tests):

```python
from terra.api.app import create_app
app = create_app(my_service)   # my_service implements TerraService
```

Interactive docs are served at `/docs` (Swagger UI) and `/redoc`.

### Health

| Method | Path        | Purpose                                            |
|--------|-------------|----------------------------------------------------|
| GET    | `/healthz`  | Liveness/readiness. `status: ok` iff a service is wired. |
| GET    | `/v1/info`  | Version + readiness + the three-tier principle line. |

---

## 3. HTTP API (`/v1`)

All resources live under the hierarchy `cases → projects → chats → notes`,
mirroring the on-disk tree `cases/<case>/projects/<project>/chats/<chat>/`.
Resource ids are the on-disk slugs.

### Cases

| Method | Path                  | Body          | Response          |
|--------|-----------------------|---------------|-------------------|
| POST   | `/v1/cases`           | `CaseCreate`  | `201 Case`        |
| GET    | `/v1/cases`           | —             | `200 [Case]`      |
| GET    | `/v1/cases/{id}`      | —             | `200 Case`        |
| DELETE | `/v1/cases/{id}`      | —             | `204`             |

### Projects

| Method | Path                                   | Body            | Response       |
|--------|----------------------------------------|-----------------|----------------|
| POST   | `/v1/cases/{c}/projects`               | `ProjectCreate` | `201 Project`  |
| GET    | `/v1/cases/{c}/projects`               | —               | `200 [Project]`|
| GET    | `/v1/cases/{c}/projects/{p}`           | —               | `200 Project`  |

### Chats

| Method | Path                                          | Body         | Response     |
|--------|-----------------------------------------------|--------------|--------------|
| POST   | `/v1/cases/{c}/projects/{p}/chats`            | `ChatCreate` | `201 Chat`   |
| GET    | `/v1/cases/{c}/projects/{p}/chats`            | —            | `200 [Chat]` |
| GET    | `/v1/cases/{c}/projects/{p}/chats/{ch}`       | —            | `200 Chat`   |

### Notes

A note is an atomic markdown note (YAML frontmatter + body). **Writes go through
the WS1 write path.** Responses are a `NoteView` = the canonical core `Note` +
its `NoteLocation` + full `Provenance`.

| Method | Path                                                   | Body         | Response        |
|--------|--------------------------------------------------------|--------------|-----------------|
| POST   | `/v1/cases/{c}/projects/{p}/chats/{ch}/notes`          | `NoteCreate` | `201 NoteView`  |
| GET    | `/v1/cases/{c}/projects/{p}/chats/{ch}/notes`          | —            | `200 [NoteView]`|
| GET    | `/v1/notes/{note_id}`                                  | —            | `200 NoteView`  |
| PATCH  | `/v1/notes/{note_id}`                                  | `NoteUpdate` | `200 NoteView`  |
| DELETE | `/v1/notes/{note_id}`                                  | —            | `204`           |
| GET    | `/v1/notes/{note_id}/backlinks`                        | —            | `200 [NoteRef]` |

`NoteUpdate` supports **optimistic concurrency**: set `expected_content_hash`
to the hash you last read; if another writer changed the note first, the API
returns `409 conflict`.

### Search (hybrid retrieval)

Dense (vector) + BM25/keyword + metadata pre-filter, fused with Reciprocal Rank
Fusion. The pre-filter (`case/project/chat/tags/note_types/date`) is applied
relationally — never by the vector index alone. Every result carries provenance.

| Method | Path          | Body / Query     | Response          |
|--------|---------------|------------------|-------------------|
| POST   | `/v1/search`  | `SearchRequest`  | `200 SearchResponse` |
| GET    | `/v1/search`  | `?q=&case_id=&limit=&mode=` | `200 SearchResponse` |

`mode` is one of `hybrid` (default), `dense`, `keyword`.

### Error envelope

Every non-2xx response uses one shape:

```json
{ "code": "not_found", "message": "Note 'x' not found.", "details": {} }
```

| HTTP | `code`                | Raised when                                         |
|------|-----------------------|-----------------------------------------------------|
| 404  | `not_found`           | case/project/chat/note missing                      |
| 409  | `conflict`            | optimistic-concurrency (`version`/hash) mismatch    |
| 409  | `lock_lost`           | a held lock's token is no longer valid              |
| 422  | `invalid_request`     | request body fails validation                       |
| 423  | `note_locked`         | the note's single-writer advisory lock is held      |
| 503  | `service_unavailable` | the engine is not wired yet                          |
| 503  | `store_error`         | a storage backend failed                            |

The `404/409/423/503-store` codes are produced by mapping the engine's own
`terra.core.interfaces.TerraError` subclasses (`NoteNotFoundError`,
`ConcurrencyError`, `LockHeldError`, `StoreError`) — the API never re-wraps them,
so behaviour is identical whether a request hits the fake or the real engine.

---

## 4. Python SDK

`terra.api.sdk.TerraClient` is a thin, typed, synchronous client. It returns the
same pydantic types the API uses, so you keep full typing and provenance.

```python
from terra.api.sdk import TerraClient

with TerraClient("http://localhost:8000") as terra:
    case = terra.create_case("Acme v. Initech")
    project = terra.create_project(case.id, "Discovery")
    chat = terra.create_chat(case.id, project.id, "Deposition prep")

    view = terra.write_note(
        case.id, project.id, chat.id,
        body="# Email\nWitness confirmed the email was sent on 2024-03-02.",
        tags=["deposition", "email"],
    )
    print(view.note.id, view.provenance.file_path)  # provenance = audit trail

    results = terra.search("when was the email sent", case_id=case.id)
    for hit in results.results:
        print(hit.score, hit.provenance.file_path, hit.snippet)
```

Errors surface as a typed `TerraClientError` carrying `status_code`, `code`,
`message`, and `details`.

Partial updates only send the fields you pass:

```python
terra.update_note(view.note.id, title="Renamed")  # body/tags untouched
```

**Testing against the app in-process** — inject Starlette's `TestClient`
(an `httpx.Client` subclass) so the sync SDK drives the async ASGI app with no
network or running server:

```python
from fastapi.testclient import TestClient
from terra.api.app import create_app

http = TestClient(create_app(my_service))
client = TerraClient(http_client=http)
```

---

## 5. Agent integration adapter (model-agnostic)

`terra.api.adapters.TerraMemoryAdapter` is the clean substrate over which agents
hand memory to one another (the hibiscus handoff). It does **not** import any LLM
SDK — the agent owns the model; Terra is only the memory.

It wraps a `TerraClient`, is bound to a `case/project/chat` scope, and exposes:

- `remember(body, …)` → write a memory note (through the write path)
- `recall(query, …)` → ranked `SearchResponse` with provenance
- `recall_context(query, …)` → a citation-annotated string ready for a prompt
- `handoff(summary, …)` → a distilled note tagged for the next agent
- `get_note(note_id)` → fetch one note

Point a second agent at the same scope and it reads the first agent's memory —
that is the agent-to-agent handoff, fully inspectable.

### As native tools

```python
memory.as_anthropic_tools()   # [{name, description, input_schema}, ...]
memory.as_openai_tools()      # [{type: "function", function: {...}}, ...]  (CrewAI-compatible)
result = memory.dispatch(tool_name, tool_input)   # -> {"content": str, "data": ...}
```

The three tools are `terra_remember`, `terra_recall`, `terra_get_note`.

### Reference: a Claude tool-use loop

The model id is the **caller's** choice (Terra never picks it), e.g.
`claude-sonnet-4-6`:

```python
import anthropic
from terra.api.sdk import TerraClient
from terra.api.adapters import TerraMemoryAdapter

terra = TerraClient("http://localhost:8000")
memory = TerraMemoryAdapter(terra, case_id=c, project_id=p, chat_id=ch)
client = anthropic.Anthropic()

messages = [{"role": "user", "content": "What did the witness confirm?"}]
resp = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    tools=memory.as_anthropic_tools(),
    messages=messages,
)
for block in resp.content:
    if block.type == "tool_use":
        result = memory.dispatch(block.name, block.input)
        messages.append({"role": "assistant", "content": resp.content})
        messages.append({
            "role": "user",
            "content": [{"type": "tool_result",
                         "tool_use_id": block.id,
                         "content": result["content"]}],
        })
```

### Reference: a CrewAI tool

```python
from crewai.tools import tool

@tool("terra_recall")
def terra_recall(query: str) -> str:
    """Search shared agent memory and return cited context."""
    return memory.recall_context(query)
```

---

## 6. Desktop surface & deployment

The same engine serves a second, **unprefixed** REST surface that the Tauri
desktop UI (WS7) consumes (full contract: `docs/desktop.md §2`). It is backed by
the **same `TerraService` facade** — `/v1` is for the SDK/server; this is for the
webview.

| Method & path | Notes |
|---|---|
| `GET /health` | `{status, version}` — readiness; **auth-exempt** for the splash poll |
| `GET/POST /cases`, `/cases/{c}/projects`, `/cases/{c}/projects/{p}/chats` | names == on-disk slugs |
| `GET /…/chats/{ch}/notes` | `[{id, type, title, updated}]` |
| `GET /notes/{id}` | `{frontmatter, body, provenance}` |
| `POST /search` | body `{query, filters: RetrievalFilter, k}` → `{results: [SearchResult]}` |
| `POST /ingest` | `multipart/form-data`: `file` + `case`/`project`/`chat` → `{note_id, file_path, type}` |

### Running the sidecar

The Tauri shell spawns the engine as documented in `docs/desktop.md §2`:

```bash
python -m terra.api --host 127.0.0.1 --port <port> --data-dir <app-data-dir> [--token <tok>]
```

`terra.api.app.main()` parses `--host/--port/--data-dir/--distribution/--token`
(token also via `$TERRA_AUTH_TOKEN`), builds the engine service for the chosen
data dir, and runs uvicorn. If the engine service is not wired yet it starts in
**degraded** mode (healthy `/health`, `503` on engine routes) rather than
crashing.

### CORS & the per-launch bearer token

- **CORS** is enabled for `tauri://localhost` (+ loopback) so the webview can
  call the engine. The engine binds loopback only.
- **Bearer token (opt-in):** pass `--token`/`$TERRA_AUTH_TOKEN` and every route
  except `/health`, `/healthz`, `/v1/info`, and the docs requires
  `Authorization: Bearer <token>` (constant-time compared; `401 unauthorized`
  otherwise). On multi-user macOS this stops another local user from reaching
  `127.0.0.1:<port>` and reading/writing memory. With no token configured the
  loopback engine is open — acceptable for single-user v0; the Tauri shell
  should generate a token and pass it via `--token`.

## 7. Dependencies

The shipped SDK (`terra.api.sdk`) imports **httpx** at runtime and the `/ingest`
multipart route needs **python-multipart**, so both must be core runtime
dependencies of the `terra` package (not just dev). FastAPI/uvicorn/pydantic are
already declared in `pyproject.toml`.

---

## 8. Testing

```bash
pytest tests/test_api.py        # routes, SDK, adapter, desktop surface, CORS, token
ruff check terra/api tests/test_api.py
mypy terra/api                  # strict
```

The suite uses an in-memory `TerraService` so WS6 is provable independently of
WS1/WS2/WS3. When the real engine lands, the same suite is the contract its
production wiring must satisfy.
