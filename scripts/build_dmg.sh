#!/usr/bin/env bash
#
# build_dmg.sh — end-to-end macOS desktop build for Terra.
#
# Pipeline:
#   1. Build the engine sidecar (universal2 PyInstaller binary).
#   2. `cargo tauri build` -> universal Terra.app.
#   3. Developer ID code-sign the .app (deep, hardened runtime, entitlements,
#      including the bundled sidecar).
#   4. Notarize the .app with Apple's notary service + staple the ticket.
#   5. Package a .dmg with create-dmg, then sign + notarize + staple the .dmg.
#
# Signing/notarization steps run ONLY when the relevant env vars are set, so the
# same script produces an unsigned dev build locally and a fully-notarized
# release in CI. Missing credentials are reported loudly — never silently
# skipped in a way that masks a release misconfiguration.
#
# Required for a SIGNED + NOTARIZED release:
#   TERRA_SIGNING_IDENTITY   e.g. "Developer ID Application: Acme Inc (TEAMID)"
#   One notarization auth method:
#     TERRA_NOTARY_PROFILE                          (a `notarytool store-credentials` profile), OR
#     TERRA_APPLE_ID + TERRA_TEAM_ID + TERRA_APPLE_PASSWORD   (app-specific password)
#
# Optional:
#   TERRA_TARGET        cargo target triple. Default: universal-apple-darwin
#   TERRA_EMBEDDER_SRC  dir holding the bge-small ONNX model to bundle
#                       (default models/bge-small-en-v1.5; see desktop/README.md)
#   SKIP_SIDECAR=1      reuse already-staged sidecars (skip step 1)
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DESKTOP_DIR="${REPO_ROOT}/desktop"
TARGET="${TERRA_TARGET:-universal-apple-darwin}"
APP_NAME="Terra"

log()  { printf '\033[1;35m[dmg]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[dmg] WARN:\033[0m %s\n' "$*" >&2; }
fail() { printf '\033[1;31m[dmg] ERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] || fail "macOS only."

# --- 1. sidecar ------------------------------------------------------------
# The sidecar build bundles the bge-small ONNX model (set TERRA_EMBEDDER_SRC if
# the model is not at the default models/bge-small-en-v1.5) and fails loudly if
# the model is missing — so the .dmg never ships with the silent HashingEmbedder
# fallback. See scripts/sidecar_pyinstaller.sh + desktop/README.md.
if [ "${SKIP_SIDECAR:-0}" = "1" ]; then
  log "SKIP_SIDECAR=1 — reusing staged sidecars."
else
  log "Building engine sidecar…"
  "${SCRIPT_DIR}/sidecar_pyinstaller.sh"
fi

# --- 1b. dependency guard (release gate) -----------------------------------
# Fail the build if torch leaked into the frozen sidecar (must be ONNX-only) and
# confirm onnxruntime is present. Runs on the staged sidecar produced above.
log "Asserting ONNX-only sidecar (no torch)…"
"${SCRIPT_DIR}/assert_no_torch.sh" || fail "Sidecar dependency guard failed (see above)."

# --- 2. tauri build --------------------------------------------------------
command -v cargo >/dev/null 2>&1 || fail "cargo not found (install Rust toolchain)."
if ! cargo tauri --version >/dev/null 2>&1; then
  log "Installing tauri-cli…"
  cargo install tauri-cli --locked
fi

# Ensure both Rust targets exist for the universal build.
if [ "${TARGET}" = "universal-apple-darwin" ]; then
  rustup target add aarch64-apple-darwin x86_64-apple-darwin >/dev/null 2>&1 || true
fi

log "Building Terra.app (target: ${TARGET})…"
( cd "${DESKTOP_DIR}" && cargo tauri build --target "${TARGET}" )

# Locate the produced .app.
BUNDLE_BASE="${DESKTOP_DIR}/src-tauri/target/${TARGET}/release/bundle"
APP_PATH="$(/usr/bin/find "${BUNDLE_BASE}/macos" -maxdepth 1 -name "${APP_NAME}.app" -print -quit 2>/dev/null || true)"
[ -n "${APP_PATH}" ] && [ -d "${APP_PATH}" ] || fail "Could not find ${APP_NAME}.app under ${BUNDLE_BASE}/macos"
log "Built ${APP_PATH} ($(lipo -archs "${APP_PATH}/Contents/MacOS/${APP_NAME}" 2>/dev/null || echo '?'))"

ENTITLEMENTS="${DESKTOP_DIR}/src-tauri/entitlements.plist"

# --- 3. code-sign ----------------------------------------------------------
sign_app() {
  [ -n "${TERRA_SIGNING_IDENTITY:-}" ] || { warn "TERRA_SIGNING_IDENTITY unset — producing an UNSIGNED build (dev only)."; return 0; }
  [ -f "${ENTITLEMENTS}" ] || fail "Missing entitlements: ${ENTITLEMENTS}"
  log "Code-signing with: ${TERRA_SIGNING_IDENTITY}"
  # Sign nested binaries first (the sidecar), then the app bundle, deep, with
  # hardened runtime + timestamp — required for notarization.
  while IFS= read -r -d '' bin; do
    codesign --force --options runtime --timestamp \
      --entitlements "${ENTITLEMENTS}" \
      --sign "${TERRA_SIGNING_IDENTITY}" "${bin}"
  done < <(/usr/bin/find "${APP_PATH}/Contents" -type f -perm -u+x -print0)
  codesign --force --options runtime --timestamp --deep \
    --entitlements "${ENTITLEMENTS}" \
    --sign "${TERRA_SIGNING_IDENTITY}" "${APP_PATH}"
  codesign --verify --deep --strict --verbose=2 "${APP_PATH}" || fail "codesign verification failed."
  log "Signed and verified ${APP_NAME}.app"
}

# --- notarization helper (used for both .app and .dmg) ---------------------
notarize() {
  local artifact="$1"
  if [ -n "${TERRA_NOTARY_PROFILE:-}" ]; then
    xcrun notarytool submit "${artifact}" --keychain-profile "${TERRA_NOTARY_PROFILE}" --wait \
      || fail "notarytool submit failed for ${artifact}"
  elif [ -n "${TERRA_APPLE_ID:-}" ] && [ -n "${TERRA_TEAM_ID:-}" ] && [ -n "${TERRA_APPLE_PASSWORD:-}" ]; then
    xcrun notarytool submit "${artifact}" \
      --apple-id "${TERRA_APPLE_ID}" --team-id "${TERRA_TEAM_ID}" --password "${TERRA_APPLE_PASSWORD}" --wait \
      || fail "notarytool submit failed for ${artifact}"
  else
    warn "No notarization credentials (TERRA_NOTARY_PROFILE or TERRA_APPLE_ID/TEAM_ID/PASSWORD) — skipping notarization of ${artifact}."
    return 1
  fi
  xcrun stapler staple "${artifact}" || fail "stapler staple failed for ${artifact}"
  log "Notarized + stapled ${artifact}"
  return 0
}

sign_app
if [ -n "${TERRA_SIGNING_IDENTITY:-}" ]; then
  notarize "${APP_PATH}" || warn "App not notarized."
fi

# --- 5. create-dmg ---------------------------------------------------------
command -v create-dmg >/dev/null 2>&1 || fail "create-dmg not found. Install: brew install create-dmg"

DIST_DIR="${REPO_ROOT}/dist"
mkdir -p "${DIST_DIR}"
DMG_PATH="${DIST_DIR}/${APP_NAME}.dmg"
rm -f "${DMG_PATH}"

log "Packaging ${DMG_PATH} with create-dmg…"
CREATE_DMG_ARGS=(
  --volname "${APP_NAME}"
  --window-size 660 420
  --icon-size 110
  --icon "${APP_NAME}.app" 180 220
  --app-drop-link 480 220
  --hide-extension "${APP_NAME}.app"
  --no-internet-enable
)
[ -n "${TERRA_SIGNING_IDENTITY:-}" ] && CREATE_DMG_ARGS+=( --codesign "${TERRA_SIGNING_IDENTITY}" )
create-dmg "${CREATE_DMG_ARGS[@]}" "${DMG_PATH}" "${APP_PATH}" \
  || fail "create-dmg failed."

if [ -n "${TERRA_SIGNING_IDENTITY:-}" ]; then
  notarize "${DMG_PATH}" || warn "DMG not notarized."
fi

log "DONE → ${DMG_PATH}"
if [ -z "${TERRA_SIGNING_IDENTITY:-}" ]; then
  warn "This is an UNSIGNED, UN-NOTARIZED build. Gatekeeper will block it on other Macs."
  warn "Set TERRA_SIGNING_IDENTITY + notarization credentials for a distributable release."
fi
