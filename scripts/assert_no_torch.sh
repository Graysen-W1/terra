#!/usr/bin/env bash
#
# assert_no_torch.sh — RELEASE-BLOCKER guard.
#
# Terra's desktop sidecar must ship the ONNX embedder ONLY — never PyTorch.
# torch would bloat the .dmg by hundreds of MB and violates the "ONNX, not
# torch" mandate. This script inspects the FROZEN PyInstaller sidecar and fails
# (exit 1) if any torch payload is bundled. Wire it into CI right after
# scripts/sidecar_pyinstaller.sh and before/at packaging.
#
# It also positively asserts that onnxruntime IS present, so a broken build
# that dropped the embedder is caught too.
#
# Resolution order for the artifact to inspect:
#   1. $1 (explicit path to the frozen binary or onedir folder)
#   2. $TERRA_SIDECAR
#   3. desktop/src-tauri/binaries/terra-engine-<triple>  (staged sidecars)
#
# Inspection strategy (first that works wins):
#   A. pyi-archive_viewer -l -r -b   (authoritative: lists the frozen TOC)
#   B. PyInstaller build TOC files under build/sidecar/work (if present)
#   C. `strings | grep` heuristic on the binary (last resort; noisy but safe)
#   D. onedir: scan the directory tree for a torch/ payload
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN_DIR="${REPO_ROOT}/desktop/src-tauri/binaries"

log()  { printf '\033[1;35m[no-torch]\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m[no-torch] PASS:\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[no-torch] FAIL:\033[0m %s\n' "$*" >&2; exit 1; }

# torch payload signatures. Deliberately broad — this is a denylist guard, so
# over-flagging (which a human can inspect) is safer than missing a bundled lib.
TORCH_RE='libtorch|torch/_C|torch/lib|(^|[ /.">])torch([ /.<"]|$)|torch_cpu|torch_python|caffe2'
# Things that are fine and must NOT trip the guard.
ONNX_RE='onnxruntime'

# --- locate artifact -------------------------------------------------------
ARTIFACT="${1:-${TERRA_SIDECAR:-}}"
if [ -z "${ARTIFACT}" ]; then
  for triple in aarch64-apple-darwin x86_64-apple-darwin; do
    cand="${BIN_DIR}/terra-engine-${triple}"
    if [ -e "${cand}" ]; then ARTIFACT="${cand}"; break; fi
  done
fi
[ -n "${ARTIFACT}" ] || fail "No sidecar found. Pass a path, set TERRA_SIDECAR, or build it first (scripts/sidecar_pyinstaller.sh)."
[ -e "${ARTIFACT}" ] || fail "Artifact does not exist: ${ARTIFACT}"
log "Inspecting frozen sidecar: ${ARTIFACT}"

# `listing` accumulates the names we will scan for torch.
listing=""
method=""

# --- D. onedir directory ---------------------------------------------------
if [ -d "${ARTIFACT}" ]; then
  method="onedir tree scan"
  listing="$(/usr/bin/find "${ARTIFACT}" -print 2>/dev/null || true)"
else
  # --- A. pyi-archive_viewer ------------------------------------------------
  PYI_VIEWER=""
  if command -v pyi-archive_viewer >/dev/null 2>&1; then
    PYI_VIEWER="pyi-archive_viewer"
  elif command -v "${TERRA_PYTHON:-python3}" >/dev/null 2>&1 \
       && "${TERRA_PYTHON:-python3}" -c "import PyInstaller.utils.cliutils.archive_viewer" >/dev/null 2>&1; then
    PYI_VIEWER="${TERRA_PYTHON:-python3} -m PyInstaller.utils.cliutils.archive_viewer"
  fi

  if [ -n "${PYI_VIEWER}" ]; then
    method="pyi-archive_viewer"
    # -l list, -r recurse into embedded archives, -b brief (names only).
    listing="$(${PYI_VIEWER} -l -r -b "${ARTIFACT}" 2>/dev/null || ${PYI_VIEWER} -l "${ARTIFACT}" 2>/dev/null || true)"
  fi

  # --- B. build TOC fallback ------------------------------------------------
  if [ -z "${listing}" ]; then
    TOC_FILES="$(/usr/bin/find "${REPO_ROOT}/build/sidecar" -type f \( -name '*.toc' -o -name 'xref-*.html' -o -name 'Analysis-*.toc' \) 2>/dev/null || true)"
    if [ -n "${TOC_FILES}" ]; then
      method="PyInstaller build TOC"
      # shellcheck disable=SC2086
      listing="$(cat ${TOC_FILES} 2>/dev/null || true)"
    fi
  fi

  # --- C. strings heuristic -------------------------------------------------
  if [ -z "${listing}" ]; then
    command -v strings >/dev/null 2>&1 || fail "Cannot inspect ${ARTIFACT}: no pyi-archive_viewer, no build TOC, and 'strings' is unavailable."
    method="strings heuristic (less precise)"
    listing="$(strings -a "${ARTIFACT}" 2>/dev/null || true)"
  fi
fi

[ -n "${listing}" ] || fail "Could not extract any contents from ${ARTIFACT} (method: ${method:-none})."
log "Inspection method: ${method}"

# --- the assertion ---------------------------------------------------------
torch_hits="$(printf '%s\n' "${listing}" | grep -iE "${TORCH_RE}" | grep -ivE 'onnx' | sort -u | head -40 || true)"
if [ -n "${torch_hits}" ]; then
  printf '\033[1;31m[no-torch] torch payload detected:\033[0m\n%s\n' "${torch_hits}" >&2
  fail "PyTorch is bundled in the sidecar. The desktop build must use the ONNX embedder ONLY (no torch). Remove torch from the engine's frozen dependencies and rebuild."
fi
ok "No torch payload found in the frozen sidecar."

# --- positive sanity: the ONNX embedder must be present --------------------
if printf '%s\n' "${listing}" | grep -iqE "${ONNX_RE}"; then
  ok "onnxruntime is present (embedder bundled)."
elif [ "${method}" = "strings heuristic (less precise)" ]; then
  log "WARN: onnxruntime not confirmed via strings heuristic — verify the embedder is bundled."
else
  fail "onnxruntime NOT found in the sidecar — the ONNX embedder appears to be missing from the build."
fi

ok "Sidecar dependency guard passed (ONNX-only, no torch)."
