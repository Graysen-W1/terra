#!/usr/bin/env bash
#
# sidecar_pyinstaller.sh — build the Terra engine as a self-contained,
# universal (arm64 + x86_64) macOS binary and stage it as a Tauri sidecar.
#
# The engine is the FastAPI core (WS6) plus the embedded SQLite + vector index
# and the ONNX embedder (WS5). It bundles NO LLM — only the ONNX embedder + its
# model weights — to keep the download lean, and binds loopback only at runtime.
#
# CRITICAL (DoD): the bge-small ONNX MODEL itself is bundled into the frozen
# binary (not just onnxruntime). A PyInstaller runtime hook then sets
# TERRA_EMBEDDER_DIR to the bundled model path at startup, so the engine loads
# the real semantic embedder instead of silently falling back to the
# non-semantic HashingEmbedder (which would make desktop "hybrid search" not
# actually semantic). If the model is missing this script FAILS the build — it
# never ships a degraded .dmg.
#
# Output: desktop/src-tauri/binaries/terra-engine-<triple> for each macOS triple
# Tauri expects (aarch64-apple-darwin, x86_64-apple-darwin). A single universal2
# binary satisfies both names, so we lipo/verify and copy accordingly.
#
# Env (override as needed):
#   TERRA_ENGINE_ENTRY   Python entry script for the engine CLI.
#                        Default: ../<repo>/terra/api/__main__.py (WS6 owns this).
#                        Must accept: --host --port --data-dir --distribution
#   TERRA_EMBEDDER_SRC   Directory holding the bge-small ONNX model to bundle:
#                        must contain model.onnx (or onnx/model.onnx) +
#                        tokenizer.json (the layout OnnxEmbedder.from_pretrained
#                        expects). Default: <repo>/models/bge-small-en-v1.5.
#                        See desktop/README.md for how to provision it.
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
EMBEDDER_SRC="${TERRA_EMBEDDER_SRC:-${REPO_ROOT}/models/bge-small-en-v1.5}"
# Folder name the model is bundled under inside the frozen binary; the runtime
# hook resolves TERRA_EMBEDDER_DIR to <_MEIPASS>/<EMBEDDER_BUNDLE_DIR>.
EMBEDDER_BUNDLE_DIR="terra_embedder"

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

# --- embedder model (DoD-critical) -----------------------------------------
# Verify the bge-small ONNX model is present BEFORE building. Without it the
# engine would silently use the non-semantic HashingEmbedder, so a missing
# model is a hard build failure — never a silent degraded .dmg.
if [ ! -d "${EMBEDDER_SRC}" ]; then
  fail "Embedder model dir not found: ${EMBEDDER_SRC}
       The .dmg MUST bundle the bge-small ONNX model or desktop hybrid search is
       not semantic (silent HashingEmbedder fallback). Provision it, e.g.:
         pip install optimum[exporters] onnx onnxruntime
         optimum-cli export onnx --model BAAI/bge-small-en-v1.5 '${EMBEDDER_SRC}'
       or download a pre-exported ONNX (model.onnx + tokenizer.json) into that dir.
       Then re-run, or set TERRA_EMBEDDER_SRC. See desktop/README.md."
fi
# Accept either model.onnx at root or under onnx/ (OnnxEmbedder.from_pretrained
# handles both layouts).
if [ -f "${EMBEDDER_SRC}/model.onnx" ]; then
  MODEL_ONNX="${EMBEDDER_SRC}/model.onnx"
elif [ -f "${EMBEDDER_SRC}/onnx/model.onnx" ]; then
  MODEL_ONNX="${EMBEDDER_SRC}/onnx/model.onnx"
else
  fail "No model.onnx under ${EMBEDDER_SRC} (looked at ./model.onnx and ./onnx/model.onnx).
       See provisioning instructions above / desktop/README.md."
fi
[ -f "${EMBEDDER_SRC}/tokenizer.json" ] \
  || fail "No tokenizer.json under ${EMBEDDER_SRC} — required by OnnxEmbedder.from_pretrained."
log "Embedder model OK: ${EMBEDDER_SRC} ($(du -sh "${EMBEDDER_SRC}" 2>/dev/null | cut -f1))"
# Nudge toward an int8 model to keep the .dmg lean + speed onefile re-extract.
# fp32 bge-small is ~130MB; int8 is ~33MB. fp32 is acceptable for v0 (we don't
# overclaim perf) — this is a size hint, not a failure.
MODEL_BYTES="$(stat -f%z "${MODEL_ONNX}" 2>/dev/null || echo 0)"
if [ "${MODEL_BYTES}" -gt 83886080 ]; then  # > 80 MiB
  log "HINT: model.onnx is $((MODEL_BYTES / 1048576))MB — an int8-quantized model.onnx (~33MB) keeps the .dmg lean and starts faster. See desktop/README.md."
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

# Runtime hook: runs inside the frozen app BEFORE the engine imports its
# embedder, pointing TERRA_EMBEDDER_DIR at the model bundled under _MEIPASS.
# `setdefault` means an explicit TERRA_EMBEDDER_DIR (e.g. set by the launcher)
# still wins, and this only applies in the frozen build (sys._MEIPASS).
RUNTIME_HOOK="${BUILD_DIR}/rthook_embedder.py"
cat > "${RUNTIME_HOOK}" <<PYHOOK
import os
import sys

meipass = getattr(sys, "_MEIPASS", None)
if meipass:
    os.environ.setdefault(
        "TERRA_EMBEDDER_DIR", os.path.join(meipass, "${EMBEDDER_BUNDLE_DIR}")
    )
PYHOOK
log "Wrote embedder runtime hook: ${RUNTIME_HOOK}"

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
  # Bundle the bge-small ONNX model under <_MEIPASS>/terra_embedder and point
  # the engine at it via the runtime hook above (DoD: real semantic embedder).
  --add-data "${EMBEDDER_SRC}:${EMBEDDER_BUNDLE_DIR}"
  --runtime-hook "${RUNTIME_HOOK}"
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

log "Done. Sidecars in ${SIDECAR_DIR} (bge-small ONNX model bundled; TERRA_EMBEDDER_DIR auto-set at runtime)."
