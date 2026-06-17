// Prevents an extra console window on Windows in release. Harmless on macOS,
// which is Terra Desktop's only shipped target.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Terra Desktop — Tauri shell.
//!
//! This process is deliberately thin. It does exactly three things:
//!   1. Boots the Terra engine (a self-contained PyInstaller binary, bundled as
//!      a Tauri *sidecar*) on a loopback-only HTTP port.
//!   2. Hands the web UI (in `../src`) the engine's base URL so it can talk to
//!      the FastAPI core over `127.0.0.1`.
//!   3. Tears the engine down cleanly when the app quits, so no orphaned
//!      process keeps the SQLite database or git working tree locked.
//!
//! All product logic — the markdown memory store, the consistency ledger, the
//! hybrid index, ingestion — lives in the engine. The engine binds ONLY to
//! `127.0.0.1`, never `0.0.0.0`: Terra Desktop is single-user and local-first,
//! and nothing should be reachable off the machine. No LLM is bundled; the
//! engine carries only the ONNX embedder. See `docs/desktop.md`.

use std::net::TcpListener;
use std::sync::Mutex;

use tauri::{Manager, RunEvent, State};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

/// Loopback host the engine binds to. Never `0.0.0.0` — see module docs.
const ENGINE_HOST: &str = "127.0.0.1";

/// Name of the bundled sidecar binary, matching `bundle.externalBin` in
/// `tauri.conf.json`. Tauri appends the target triple (e.g.
/// `terra-engine-aarch64-apple-darwin`) when bundling; the runtime resolves the
/// correct one for the current platform.
const SIDECAR_NAME: &str = "terra-engine";

/// Shared, immutable-after-startup runtime state exposed to the web UI.
struct EngineState {
    /// e.g. `http://127.0.0.1:8787` — the base URL the UI calls.
    base_url: String,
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
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(
            tauri_plugin_log::Builder::new()
                .level(log::LevelFilter::Info)
                .build(),
        )
        .invoke_handler(tauri::generate_handler![engine_url])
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

            // Spawn the engine sidecar. The engine is expected to accept these
            // flags (contract shared with WS5/WS6) and bind loopback-only:
            //   --host 127.0.0.1 --port <port> --data-dir <path>
            let sidecar = app
                .shell()
                .sidecar(SIDECAR_NAME)
                .expect("locate bundled terra-engine sidecar")
                .args([
                    "--host",
                    ENGINE_HOST,
                    "--port",
                    &port.to_string(),
                    "--data-dir",
                    &data_dir.to_string_lossy(),
                ]);

            let (mut rx, child) = sidecar.spawn().expect("spawn terra-engine sidecar");

            app.manage(EngineState {
                base_url,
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
            // Kill the engine on quit so we never leave an orphaned process
            // holding the SQLite lock or the git index. `kill` consumes the
            // child, so we `take` it out of the Option.
            if let RunEvent::Exit = event {
                if let Some(state) = app_handle.try_state::<EngineState>() {
                    if let Ok(mut guard) = state.child.lock() {
                        if let Some(child) = guard.take() {
                            log::info!("Shutting down Terra engine (pid {})", child.pid());
                            if let Err(e) = child.kill() {
                                log::error!("failed to kill engine sidecar: {e}");
                            }
                        }
                    }
                }
            }
        });
}
