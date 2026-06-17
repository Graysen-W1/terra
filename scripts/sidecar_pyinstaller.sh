#!/usr/bin/env bash
#
# sidecar_pyinstaller.sh — build the Terra engine as a self-contained,
# universal (arm64 + x86_64) macOS binary and stage it as a Tauri sidecar.
#
# The engine is the FastAPI core (WS6) plus the embedded SQLite + vector index
# and the ONNX embedder (WS5). It bundles NO LLM — only the ONNX embedder — to
# keep the download lean, and binds loopback only at runtime.
#
# Output: desktop/src-tauri/binaries/terra-engine-<triple> for each macOS triple
# Tauri expects (aarch64-apple-darwin, x86_64-apple-darwin). A single universal2
# binary satisfies both names, so we lipo/verify and copy accordingly.
#
# Env (override as needed):
#   TERRA_ENGINE_ENTRY   Python entry script for the engine CLI.
#                        Default: ../<repo>/terra/api/__main__.py (WS6 owns this).
#                        Must accept: --host --port --data-dir
#   TERRA_PYTHON         Python interpreter to build with (should be universal2).
#                        Default: python3
#   TERRA_PYINSTALLER_ARGS  Extra args appended to pyinstaller (hidden imports,
#                           collect-data for onnxruntime/tokenizers, etc.).
#
set -euo pipefail

# --- resolve paths ---------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SIDECAR_DIR="${REPO_ROOT}/desktop/src-tauri/binaries"
BUILD_DIR="${REPO_ROOT}/build/sidecar"

PYTHON="${TERRA_PYTHON:-python3}"
ENTRY="${TERRA_ENGINE_ENTRY:-${REPO_ROOT}/terra/api/__main__.py}"
BIN_NAME="terra-engine"

log()  { printf '\033[1;35m[sidecar]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[sidecar] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# --- preflight -------------------------------------------------------------
[ "$(uname -s)" = "Darwin" ] || fail "macOS only (uname=$(uname -s))."
command -v "${PYTHON}" >/dev/null 2>&1 || fail "Python not found: ${PYTHON}"

if [ ! -f "${ENTRY}" ]; then
  fail "Engine entry script not found: ${ENTRY}
       Set TERRA_ENGINE_ENTRY to the engine CLI (must accept --host --port --data-dir).
       This is owned by WS6 (API/SDK); coordinate if the path differs."
fi

if ! "${PYTHON}" -m PyInstaller --version >/dev/null 2>&1; then
  log "PyInstaller not installed in ${PYTHON}; installing into the active environment…"
  "${PYTHON}" -m pip install --upgrade pyinstaller || fail "pip install pyinstaller failed."
fi

# Warn (do not fail) if the interpreter is not universal2 — single-arch builds
# still work but cannot produce a universal app.
PY_ARCHS="$(lipo -archs "$("${PYTHON}" -c 'import sys; print(sys.executable)')" 2>/dev/null || echo "unknown")"
log "Building engine with ${PYTHON} (interpreter archs: ${PY_ARCHS})"
case "${PY_ARCHS}" in
  *arm64*x86_64*|*x86_64*arm64*) TARGET_ARCH="universal2" ;;
  *) TARGET_ARCH="" ; log "WARNING: interpreter is not universal2 — producing a single-arch sidecar." ;;
esac

# --- build -----------------------------------------------------------------
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}" "${SIDECAR_DIR}"

PI_ARGS=(
  --noconfirm
  --clean
  --onefile
  --name "${BIN_NAME}"
  --distpath "${BUILD_DIR}/dist"
  --workpath "${BUILD_DIR}/work"
  --specpath "${BUILD_DIR}"
  # ONNX embedder + tokenizers ship data files PyInstaller misses by default.
  --collect-all onnxruntime
  --collect-all tokenizers
  --hidden-import uvicorn.logging
  --hidden-import uvicorn.protocols.http.auto
  --hidden-import uvicorn.protocols.websockets.auto
  --hidden-import uvicorn.lifespan.on
)
[ -n "${TARGET_ARCH}" ] && PI_ARGS+=( --target-arch "${TARGET_ARCH}" )
# shellcheck disable=SC2206
[ -n "${TERRA_PYINSTALLER_ARGS:-}" ] && PI_ARGS+=( ${TERRA_PYINSTALLER_ARGS} )

log "Running PyInstaller…"
"${PYTHON}" -m PyInstaller "${PI_ARGS[@]}" "${ENTRY}"

BUILT="${BUILD_DIR}/dist/${BIN_NAME}"
[ -f "${BUILT}" ] || fail "PyInstaller did not produce ${BUILT}"
chmod +x "${BUILT}"
log "Built engine archs: $(lipo -archs "${BUILT}" 2>/dev/null || echo unknown)"

# --- stage per Tauri target triple ----------------------------------------
# Tauri resolves binaries/<name>-<triple>; copy the (universal) binary to each
# macOS triple so `cargo tauri build` finds it whether building per-arch or
# universal-apple-darwin.
for triple in aarch64-apple-darwin x86_64-apple-darwin; do
  dest="${SIDECAR_DIR}/${BIN_NAME}-${triple}"
  cp "${BUILT}" "${dest}"
  chmod +x "${dest}"
  log "Staged ${dest}"
done

log "Done. Sidecars in ${SIDECAR_DIR}"
