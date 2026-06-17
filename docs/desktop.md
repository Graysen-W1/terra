# Terra Desktop (macOS .dmg)

Terra Desktop is the single-user, double-click distribution of Terra. It wraps
the **same** Terra engine that the Docker server runs, but with **embedded**
backends (SQLite + an embedded vector index + an ONNX embedder) instead of
Postgres + Qdrant. No Docker, no servers, no cloud — everything runs locally.

This document explains how the desktop app is put together, how to develop it,
and how the macOS build/sign/notarize/.dmg pipeline works. It is meant to be
readable by someone who has never touched Tauri before.

---

## 1. Architecture at a glance

```
┌──────────────────────────────────────────────────────────────┐
│  Terra.app  (Tauri)                                            │
│                                                                │
│  ┌───────────────┐         spawns          ┌────────────────┐  │
│  │  Rust shell    │ ──────────────────────▶ │ terra-engine    │ │
│  │ (src-tauri)    │  sidecar (PyInstaller)  │ FastAPI core    │ │
│  │                │                         │ + SQLite        │ │
│  │  - picks port  │ ◀──── HTTP 127.0.0.1 ──── │ + vec index    │ │
│  │  - kills child │                         │ + ONNX embedder │ │
│  └───────┬────────┘                         └───────┬────────┘  │
│          │ engine_url (Tauri command)               │           │
│  ┌───────▼────────┐                          reads/writes       │
│  │  Web UI (src)  │                                 ▼           │
│  │  vanilla JS    │                    ~/Library/Application     │
│  │  cases→…→chats │                    Support/com.terra.desktop │
│  │  md viewer     │                      ├── markdown tree       │
│  │  hybrid search │                      ├── terra.sqlite (meta  │
│  │  doc ingest    │                      │    + consistency ledger)│
│  └────────────────┘                      └── vector index         │
└──────────────────────────────────────────────────────────────┘
```

Three moving parts:

1. **Rust shell** (`desktop/src-tauri/src/main.rs`) — intentionally tiny. It
   boots the engine sidecar on a free loopback port **in the `desktop`
   distribution** (embedded backends), generates a **random per-launch bearer
   token**, exposes the URL + token to the UI via the `engine_url` /
   `engine_token` Tauri commands, streams engine logs into the app log, and on
   quit **shuts the engine down gracefully** (SIGTERM → wait → SIGKILL) so
   SQLite can checkpoint its WAL and nothing is left holding the DB lock or git
   index.
2. **Engine sidecar** (`terra-engine`) — the Terra FastAPI core (WS6) packaged
   as a self-contained universal binary by PyInstaller, carrying the embedded
   stores (WS5) and the ONNX embedder (WS3). **No LLM is bundled** — Terra is
   the memory layer; agents connect *to* it. It binds **loopback only**.
3. **Web UI** (`desktop/src/`) — a dependency-free HTML/CSS/JS app: a
   cases→projects→chats browser, a markdown note viewer (with provenance), a
   hybrid-search box, and document/image ingest. No bundler, no CDN.

### Why Tauri (not Electron)

Chosen for small bundle size and clean sidecar bundling. The Rust shell adds a
few MB versus Electron's ~150 MB Chromium; the engine + ONNX embedder dominate
the download, so keeping the shell lean matters.

### Why a sidecar (not in-process)

The engine is Python/FastAPI; embedding it as a separate process keeps the
boundary clean (the UI talks HTTP, exactly like the server form), lets the
engine crash/restart independently, and avoids embedding a Python interpreter
into the Rust binary. The trade-off is a short boot wait, handled by the UI's
health-poll splash logic.

---

## 2. The engine HTTP contract

The Rust shell launches the sidecar as:

```
TERRA_AUTH_TOKEN=<tok> \
terra-engine --host 127.0.0.1 --port <port> --data-dir <app-data-dir> \
             --distribution desktop
```

`--distribution desktop` selects the embedded backends (SQLite + embedded
vector index + ONNX embedder). The per-launch bearer token is passed through
the **`TERRA_AUTH_TOKEN` environment variable, never on the command line**
(argv is readable via `ps`/`/proc` by other local users, which would leak the
token). The engine accepts `--token` too for manual launches, but the shell
uses the env form. The engine entry is `terra.api` (`python -m terra.api`),
frozen by `scripts/sidecar_pyinstaller.sh`.

The UI (see `desktop/src/app.js`) consumes the **unprefixed** desktop REST
surface. It is owned by **WS6 (API/SDK)** — the authoritative contract is
`docs/api.md §6`; this page documents what the desktop UI depends on and is
kept in sync with it. (The `/v1/*` surface in `docs/api.md` is for the
SDK/server; the desktop UI uses the unprefixed routes below, backed by the same
`TerraService` facade.)

| Method & path | Purpose | Response |
|---|---|---|
| `GET /health` | readiness + version | `{ "status": "ok", "version": "…" }` |
| `GET /cases` | list cases | `[{ "name": "…" }, …]` |
| `POST /cases` | create case | `{ "name": "…" }` |
| `GET /cases/{case}/projects` | list projects | `[{ "name": "…" }]` |
| `POST /cases/{case}/projects` | create project | `{ "name": "…" }` |
| `GET /cases/{case}/projects/{project}/chats` | list chats | `[{ "name": "…" }]` |
| `POST /cases/{case}/projects/{project}/chats` | create chat | `{ "name": "…" }` |
| `GET /…/chats/{chat}/notes` | list notes in a chat | `[{ "id", "type", "title", "updated" }]` |
| `GET /notes/{id}` | fetch one note | `{ "frontmatter", "body", "provenance" }` |
| `POST /search` | hybrid search | `{ "results": [SearchResult] }` |
| `POST /ingest` | ingest a document/image | `{ "note_id", … }` |

`provenance` mirrors `terra.core.interfaces.Provenance`:
`{ note_id, file_path, git_rev, heading_breadcrumb, chunk_id }`. Each search hit
mirrors `SearchResult`: `{ note_id, score, snippet, provenance,
matched_channels[] }`. Every retrieval the UI shows therefore carries its
file path + git revision — the **auditability moat**, surfaced end-to-end.

`POST /search` body:

```json
{ "query": "…", "filters": { "case": "…", "project": "…", "chat": "…" }, "k": 20 }
```

`filters` is the metadata pre-filter (`RetrievalFilter`), applied relationally
before dense + keyword fusion (RRF). The UI scopes the filter to the current
case/project/chat selection.

`POST /ingest` is `multipart/form-data` with a `file` part plus `case`,
`project`, `chat` text fields. The engine parses/OCRs the file, writes a
markdown note capturing the extracted text + a link to the preserved binary,
and indexes it.

Errors use WS6's envelope `{ "code", "message", "details" }` (the UI's `api()`
surfaces `message`). Status codes: `404 not_found`, `409 conflict`/`lock_lost`,
`422 invalid_request`, `423 note_locked`, `503 service_unavailable`/`store_error`,
`401 unauthorized` (bad/missing token).

> **CORS:** the webview origin is `tauri://localhost` (macOS); the engine
> enables CORS for it (+ loopback). The engine binds loopback only.
>
> **Auth (per-launch bearer token):** the engine accepts `$TERRA_AUTH_TOKEN`
> (or `--token <tok>`); when set, every route **except** `/health` requires
> `Authorization: Bearer <tok>`. The Tauri shell **generates a 256-bit random
> token** per launch (from `/dev/urandom`) and passes it to the sidecar via the
> **`TERRA_AUTH_TOKEN` environment variable — never on the command line**, since
> argv is world-readable via `ps`/`/proc` and would leak the token to other
> local users (defeating the multi-user threat it guards against). It exposes
> the token to the UI via the `engine_token` command — `app.js` reads it
> (`resolveEngineToken`) and attaches the header automatically. This prevents
> another local user on a multi-user Mac from reaching `127.0.0.1:<port>`. If
> token generation fails the shell logs a warning and runs the engine tokenless
> (open on loopback) rather than refusing to start.

---

## 3. Layout

```
desktop/
├── README.md                  # quick start
├── src/                       # web UI (no build step)
│   ├── index.html             # markup + inline CSS
│   └── app.js                 # all UI logic + safe markdown renderer
└── src-tauri/                 # Rust shell
    ├── Cargo.toml
    ├── build.rs
    ├── tauri.conf.json        # window, CSP, bundle + sidecar config
    ├── entitlements.plist      # Hardened Runtime entitlements (notarization)
    ├── capabilities/default.json
    ├── icons/                 # app icon set (generated; see icons/README.md)
    ├── binaries/              # staged sidecars: terra-engine-<triple>
    └── src/main.rs            # boots/kills the engine sidecar

scripts/
├── sidecar_pyinstaller.sh     # build engine -> universal sidecar
└── build_dmg.sh               # full build → sign → notarize → .dmg
```

---

## 4. Development

### Prerequisites

- **Rust** (stable) + the Tauri CLI: `cargo install tauri-cli --locked`
- **Xcode Command Line Tools**: `xcode-select --install`
- **Python 3.12** (ideally a `universal2` build) for the engine sidecar
- For releases: `brew install create-dmg`, an Apple Developer ID, and a notary
  credential profile (see §6)

### Run the engine on its own (fastest UI loop)

```sh
# Terminal 1 — run the engine directly (owned by WS6):
python -m terra.api --host 127.0.0.1 --port 8787 --data-dir ~/TerraDevData

# Terminal 2 — open desktop/src/index.html in a browser, OR run the shell:
cd desktop && cargo tauri dev
```

The UI defaults to `http://127.0.0.1:8787` when the `engine_url` command is
unavailable (i.e. opened in a plain browser), so you can iterate on the UI with
just the engine running.

### Run the full app in dev

```sh
# 1. Build/stage the sidecar once (so the shell can spawn it):
./scripts/sidecar_pyinstaller.sh
# 2. Launch the Tauri shell (it will spawn the staged sidecar):
cd desktop && cargo tauri dev
```

`cargo tauri dev` picks a free loopback port, spawns
`binaries/terra-engine-<triple>`, and hands the URL to the UI.

---

## 5. The web UI

`app.js` is plain ES, no framework. Highlights:

- **No silent failures.** Every engine call goes through `api()`, which throws
  on non-2xx with the engine's error detail; callers surface it in an error
  banner.
- **XSS-safe markdown.** The note viewer ships a tiny renderer that
  **HTML-escapes input first**, then applies a small markdown subset (headings,
  emphasis, code, lists, blockquotes, links, `[[wiki-links]]`). No third-party
  renderer (the CSP forbids CDN scripts and there is no bundler). `[[note-id]]`
  links load the target note in place — the Zettelkasten traversal.
- **Provenance front-and-centre.** The viewer and every search hit render the
  file path + git revision + note id.
- **Scoped hybrid search.** The search filter is built from the current
  case/project/chat selection and sent as `RetrievalFilter`.
- **Ingest.** Button + drag-and-drop upload a file as multipart to `/ingest`.

The **Content-Security-Policy** (in `tauri.conf.json`) allows scripts only from
`'self'`, styles inline, and network connections only to `127.0.0.1`/`localhost`
— nothing remote. `withGlobalTauri` is enabled so the no-bundler UI can call
`invoke()` directly.

---

## 6. macOS build, sign, notarize, .dmg

Two scripts, both idempotent and safe to re-run:

### `scripts/sidecar_pyinstaller.sh`

Builds the engine into a single self-contained binary with PyInstaller,
targeting **`universal2`** (arm64 + x86_64) when the Python interpreter is
universal. It `--collect-all`s `onnxruntime` and `tokenizers` (whose data files
PyInstaller misses by default), then stages the result as both
`binaries/terra-engine-aarch64-apple-darwin` and
`binaries/terra-engine-x86_64-apple-darwin` so Tauri finds the sidecar whether
building per-arch or universal.

Key env vars:

| Var | Meaning | Default |
|---|---|---|
| `TERRA_ENGINE_ENTRY` | engine CLI entry script (accepts `--host/--port/--data-dir`) | `terra/api/__main__.py` |
| `TERRA_PYTHON` | interpreter to build with | `python3` |
| `TERRA_PYINSTALLER_ARGS` | extra PyInstaller flags (hidden imports, etc.) | — |

### `scripts/build_dmg.sh`

The full release pipeline:

1. Build the sidecar (`sidecar_pyinstaller.sh`) unless `SKIP_SIDECAR=1`.
2. `cargo tauri build --target universal-apple-darwin` → universal `Terra.app`.
3. **Code-sign** the app *deep* with the Hardened Runtime + timestamp +
   `entitlements.plist`, signing nested executables (the sidecar) first.
4. **Notarize** with `xcrun notarytool … --wait`, then **staple**.
5. **Package** the `.dmg` with `create-dmg` (drag-to-Applications layout), then
   sign + notarize + staple the `.dmg`.

Signing/notarization run **only** when credentials are present, so the same
script produces an unsigned dev build locally and a notarized release in CI.
A missing credential is reported loudly — never silently masked.

Release env vars:

| Var | Meaning |
|---|---|
| `TERRA_SIGNING_IDENTITY` | e.g. `Developer ID Application: Acme Inc (TEAMID)` |
| `TERRA_NOTARY_PROFILE` | a `notarytool store-credentials` profile name (preferred) |
| `TERRA_APPLE_ID` / `TERRA_TEAM_ID` / `TERRA_APPLE_PASSWORD` | alt. notary auth (app-specific password) |
| `TERRA_TARGET` | cargo target triple (default `universal-apple-darwin`) |
| `SKIP_SIDECAR=1` | reuse already-staged sidecars |

One-time notary credential setup:

```sh
xcrun notarytool store-credentials terra-notary \
  --apple-id "you@example.com" --team-id "TEAMID" --password "app-specific-pw"
export TERRA_NOTARY_PROFILE=terra-notary
export TERRA_SIGNING_IDENTITY="Developer ID Application: Acme Inc (TEAMID)"
```

Build a release:

```sh
./scripts/build_dmg.sh        # → dist/Terra.dmg (signed + notarized + stapled)
```

### Entitlements & notarization notes

The engine is a PyInstaller binary whose embedded CPython loads compiled
extensions at runtime. `entitlements.plist` therefore enables
`allow-unsigned-executable-memory`, `allow-dyld-environment-variables`,
`allow-jit`, and `disable-library-validation` — the standard set for shipping an
embedded-interpreter sidecar under the Hardened Runtime. `network.client` is
present only so the webview can reach `127.0.0.1`.

### Icons

`tauri.conf.json` references an icon set not yet committed. Drop a ≥1024×1024
hibiscus master at `desktop/src-tauri/icons/icon.png` and run
`cargo tauri icon icons/icon.png` to generate the full set. See
`desktop/src-tauri/icons/README.md`.

---

## 7. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| UI shows "engine offline" | Sidecar failed to spawn or crashed. Check the app log (`~/Library/Logs/com.terra.desktop/`); the engine's stdout/stderr is streamed there. |
| "Cannot reach the Terra engine" | Wrong port / engine not up yet. The UI retries `/health` for ~30s on launch. |
| Search/ingest blocked by CORS | Engine must allow the `tauri://localhost` origin (WS6). |
| Gatekeeper blocks the app on another Mac | Build was unsigned/un-notarized. Set `TERRA_SIGNING_IDENTITY` + notary creds and rebuild. |
| `cargo tauri build` can't find the sidecar | Run `./scripts/sidecar_pyinstaller.sh` first (or `SKIP_SIDECAR` was set wrongly). |
| Notarization rejected for entitlements | Confirm the Hardened Runtime entitlements above are applied to the app *and* the nested sidecar. |
