// Prevents an extra console window on Windows in release. Harmless on macOS,
// which is Terra Desktop's only shipped target.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Terra Desktop — Tauri shell.
//!
//! This process is deliberately thin. It does exactly these things:
//!   1. Boots the Terra engine (a self-contained PyInstaller binary, bundled as
//!      a Tauri *sidecar*) on a loopback-only HTTP port, in the **desktop**
//!      distribution (embedded SQLite + sqlite-vec + ONNX embedder — no Docker).
//!   2. Generates a random per-launch bearer token and hands the web UI (in
//!      `../src`) both the engine's base URL and that token, so the UI can talk
//!      to — and authenticate against — the FastAPI core over `127.0.0.1`.
//!   3. Tears the engine down **gracefully** (SIGTERM, then wait, then SIGKILL)
//!      when the app quits, so SQLite can checkpoint/flush its WAL and no
//!      orphaned process keeps the database or git working tree locked.
//!
//! All product logic — the markdown memory store, the consistency ledger, the
//! hybrid index, ingestion — lives in the engine. The engine binds ONLY to
//! `127.0.0.1`, never `0.0.0.0`: Terra Desktop is single-user and local-first,
//! and nothing should be reachable off the machine. No LLM is bundled; the
//! engine carries only the ONNX embedder. See `docs/desktop.md`.

use std::io::Read;
use std::net::TcpListener;
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, RunEvent, State};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

/// Loopback host the engine binds to. Never `0.0.0.0` — see module docs.
const ENGINE_HOST: &str = "127.0.0.1";

/// Engine distribution: the desktop app always runs the EMBEDDED backends
/// (SQLite + sqlite-vec + ONNX), never the server form (Postgres + Qdrant).
const ENGINE_DISTRIBUTION: &str = "desktop";

/// How long to wait for the engine to exit on SIGTERM before SIGKILL.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(3);

/// Name of the bundled sidecar binary, matching `bundle.externalBin` in
/// `tauri.conf.json`. Tauri appends the target triple (e.g.
/// `terra-engine-aarch64-apple-darwin`) when bundling; the runtime resolves the
/// correct one for the current platform.
const SIDECAR_NAME: &str = "terra-engine";

/// Shared, immutable-after-startup runtime state exposed to the web UI.
struct EngineState {
    /// e.g. `http://127.0.0.1:8787` — the base URL the UI calls.
    base_url: String,
    /// Per-launch bearer token the engine enforces on every route except
    /// `/health`. Empty string if token generation failed (the engine then runs
    /// open on loopback — acceptable single-user fallback).
    token: String,
    /// Handle to the running engine so we can kill it on exit. `None` once
    /// taken (after a kill) or if the sidecar failed to spawn.
    child: Mutex<Option<CommandChild>>,
}

/// Returns the engine's base URL to the web UI.
///
/// The UI invokes this once at startup (`window.__TAURI__.core.invoke`) and
/// uses it as the prefix for every `/cases`, `/search`, `/ingest`, … request.
#[tauri::command]
fn engine_url(state: State<'_, EngineState>) -> String {
    state.base_url.clone()
}

/// Returns the per-launch bearer token to the web UI (empty string if none).
///
/// `app.js` attaches it as `Authorization: Bearer <token>` on every engine
/// request. Kept loopback-only and never logged.
#[tauri::command]
fn engine_token(state: State<'_, EngineState>) -> String {
    state.token.clone()
}

/// Generates a 256-bit random token from the OS CSPRNG, hex-encoded.
///
/// Reads exactly 32 bytes from `/dev/urandom` (present on macOS). Returns `None`
/// on failure so the caller can fall back to running the engine without a token
/// rather than refusing to start. NOTE: `std::fs::read` must NOT be used here —
/// `/dev/urandom` is an endless stream and would never reach EOF; we read a
/// fixed number of bytes with `read_exact`.
fn generate_token() -> Option<String> {
    let mut file = std::fs::File::open("/dev/urandom").ok()?;
    let mut buf = [0u8; 32];
    file.read_exact(&mut buf).ok()?;
    let mut hex = String::with_capacity(64);
    for byte in buf {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Some(hex)
}

/// Picks a free loopback TCP port by binding to `:0` and reading back the
/// assigned port, then immediately releasing it for the engine to claim.
///
/// There is a tiny TOCTOU window between release and the engine binding, but on
/// a single-user desktop the practical collision risk is negligible, and the
/// alternative (a hard-coded port) collides far more often. Honours an explicit
/// `TERRA_PORT` override for debugging against a manually-launched engine.
fn choose_engine_port() -> Result<u16, std::io::Error> {
    if let Ok(p) = std::env::var("TERRA_PORT") {
        if let Ok(p) = p.parse::<u16>() {
            return Ok(p);
        }
    }
    let listener = TcpListener::bind((ENGINE_HOST, 0))?;
    let port = listener.local_addr()?.port();
    // `listener` drops here, freeing the port for the engine.
    Ok(port)
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(
            tauri_plugin_log::Builder::new()
                .level(log::LevelFilter::Info)
                .build(),
        )
        .invoke_handler(tauri::generate_handler![engine_url, engine_token])
        .setup(|app| {
            // Per-user data directory, e.g.
            // ~/Library/Application Support/com.terra.desktop/. The engine
            // stores the markdown tree, the SQLite metadata/ledger DB, and the
            // embedded vector index under here. Created if missing.
            let data_dir = app
                .path()
                .app_data_dir()
                .expect("resolve app data dir");
            std::fs::create_dir_all(&data_dir)
                .expect("create app data dir");

            let port = choose_engine_port().expect("choose a free engine port");
            let base_url = format!("http://{ENGINE_HOST}:{port}");
            log::info!("Terra engine will listen on {base_url}");

            // Per-launch bearer token. If generation fails we run tokenless
            // (open on loopback) rather than refusing to start.
            let token = generate_token().unwrap_or_else(|| {
                log::warn!("could not generate an auth token; engine will run without one");
                String::new()
            });

            // Spawn the engine sidecar (contract: WS6 `python -m terra.api`).
            // Bind loopback-only, embedded backends:
            //   --host 127.0.0.1 --port <port> --data-dir <path> --distribution desktop
            let args: Vec<String> = vec![
                "--host".into(),
                ENGINE_HOST.into(),
                "--port".into(),
                port.to_string(),
                "--data-dir".into(),
                data_dir.to_string_lossy().into_owned(),
                "--distribution".into(),
                ENGINE_DISTRIBUTION.into(),
            ];

            let mut command = app
                .shell()
                .sidecar(SIDECAR_NAME)
                .expect("locate bundled terra-engine sidecar")
                .args(args);

            // The bearer token is passed via the child ENVIRONMENT, never on the
            // command line: argv is world-readable via `ps`/`/proc`, which would
            // leak the token to any other local user — defeating the exact
            // multi-user threat the token exists to prevent. The engine reads
            // $TERRA_AUTH_TOKEN (terra/api/app.py).
            if !token.is_empty() {
                command = command.env("TERRA_AUTH_TOKEN", &token);
            }

            let (mut rx, child) = command.spawn().expect("spawn terra-engine sidecar");

            app.manage(EngineState {
                base_url,
                token,
                child: Mutex::new(Some(child)),
            });

            // Drain the engine's stdout/stderr into the app log so engine
            // failures are diagnosable from the user's log file rather than
            // being swallowed silently. The UI polls `/health` for readiness;
            // we do not block startup on it here.
            tauri::async_runtime::spawn(async move {
                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(bytes) => {
                            log::info!("[engine] {}", String::from_utf8_lossy(&bytes));
                        }
                        CommandEvent::Stderr(bytes) => {
                            log::warn!("[engine] {}", String::from_utf8_lossy(&bytes));
                        }
                        CommandEvent::Error(err) => {
                            log::error!("[engine] sidecar error: {err}");
                        }
                        CommandEvent::Terminated(payload) => {
                            // If the engine dies the UI's requests will fail and
                            // surface an error banner; we record the cause here.
                            log::error!(
                                "[engine] terminated (code={:?}, signal={:?})",
                                payload.code,
                                payload.signal
                            );
                            break;
                        }
                        _ => {}
                    }
                }
            });

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Terra Desktop")
        .run(|app_handle, event| {
            // Shut the engine down gracefully on quit: SIGTERM first so uvicorn
            // stops accepting requests and SQLite checkpoints/flushes its WAL,
            // then SIGKILL only if it overstays the grace window. This avoids
            // leaving an orphaned process holding the DB lock or git index, and
            // avoids the abrupt-termination WAL recovery a bare SIGKILL causes.
            if let RunEvent::Exit = event {
                if let Some(state) = app_handle.try_state::<EngineState>() {
                    if let Ok(mut guard) = state.child.lock() {
                        if let Some(child) = guard.take() {
                            shutdown_engine(child);
                        }
                    }
                }
            }
        });
}

/// Gracefully stops the engine: SIGTERM, wait up to `SHUTDOWN_GRACE`, then
/// SIGKILL if still alive. Uses `kill(pid, 0)` to poll liveness rather than
/// relying on the async event loop (which may already be winding down at exit).
fn shutdown_engine(child: CommandChild) {
    let pid = child.pid() as libc::pid_t;
    log::info!("Shutting down Terra engine (pid {pid}) via SIGTERM");
    // SAFETY: `kill` is a thin libc call; passing our own child's pid + SIGTERM.
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }

    let deadline_steps = SHUTDOWN_GRACE.as_millis() / 100;
    let mut exited = false;
    for _ in 0..deadline_steps {
        // `kill(pid, 0)` returns 0 while the process exists; non-zero (ESRCH)
        // once it's gone. It's our own child, so EPERM is not a concern.
        if unsafe { libc::kill(pid, 0) } != 0 {
            exited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    if exited {
        log::info!("Terra engine exited gracefully");
    } else {
        log::warn!(
            "Terra engine did not exit within {:?}; sending SIGKILL",
            SHUTDOWN_GRACE
        );
        if let Err(e) = child.kill() {
            log::error!("failed to SIGKILL engine sidecar: {e}");
        }
    }
}
