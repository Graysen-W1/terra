# Terra Desktop

The single-user, double-click **macOS** distribution of Terra. It runs the same
Terra engine as the Docker server, but with **embedded** backends (SQLite + an
embedded vector index + an ONNX embedder) — no Docker, no servers, no cloud.

> Full design, the engine HTTP contract, and the build/sign/notarize pipeline
> live in [`../docs/desktop.md`](../docs/desktop.md). This file is the quick
> start.

## What's here

```
desktop/
├── src/            # web UI (vanilla HTML/CSS/JS — no bundler, no CDN)
│   ├── index.html  # markup + inline styles
│   └── app.js      # UI logic + XSS-safe markdown renderer + engine client
└── src-tauri/      # thin Rust shell that boots/kills the engine sidecar
    ├── src/main.rs
    ├── tauri.conf.json
    ├── entitlements.plist
    ├── capabilities/
    ├── icons/
    └── binaries/   # staged engine sidecars: terra-engine-<triple>
```

The Rust shell does three things: pick a free loopback port, spawn the engine
as a **PyInstaller sidecar** (`terra-engine`) on it, hand the URL to the UI, and
kill the engine on quit. No LLM is bundled — agents connect *to* Terra.

## Prerequisites

- Rust (stable) + `cargo install tauri-cli --locked`
- Xcode Command Line Tools: `xcode-select --install`
- Python 3.12 (ideally `universal2`) for the engine sidecar
- Releases only: `brew install create-dmg`, an Apple Developer ID + notary creds

## Develop

```sh
# Fastest UI loop — run the engine directly, open the UI in a browser:
python -m terra.api --host 127.0.0.1 --port 8787 --data-dir ~/TerraDevData
# then open desktop/src/index.html (UI defaults to 127.0.0.1:8787)

# Full app:
./scripts/sidecar_pyinstaller.sh      # build + stage the engine sidecar once
cd desktop && cargo tauri dev          # launches the shell, which spawns it
```

## Build a release .dmg

```sh
export TERRA_SIGNING_IDENTITY="Developer ID Application: Acme Inc (TEAMID)"
export TERRA_NOTARY_PROFILE=terra-notary   # from `xcrun notarytool store-credentials`
./scripts/build_dmg.sh                      # → dist/Terra.dmg (signed + notarized)
```

Without signing credentials the script still produces an unsigned dev build and
says so loudly. See [`../docs/desktop.md`](../docs/desktop.md) §6 for details.
