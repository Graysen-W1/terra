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

## The embedder model (required — bundled into the app)

Terra's hybrid search is only **semantic** when the real ONNX embedder is
present. The engine loads it from `TERRA_EMBEDDER_DIR`; if that is unset it
silently falls back to a non-semantic `HashingEmbedder`. So the desktop build
**bundles the model into the frozen sidecar** and the sidecar's PyInstaller
runtime hook auto-sets `TERRA_EMBEDDER_DIR` to the bundled path at startup — no
launcher configuration needed. `scripts/sidecar_pyinstaller.sh` **fails the
build** if the model is missing, so a degraded (hash-only) `.dmg` can never ship.

- **Model:** [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5)
  — 384-dim sentence embedder, run via ONNX Runtime (**no torch**).
- **License:** MIT (model weights). Redistributable in the `.dmg`; keep the
  model's `LICENSE`/attribution alongside the weights.
- **Layout expected** by `OnnxEmbedder.from_pretrained` (`terra/stores/onnx_embedder.py`):
  a directory containing `model.onnx` (or `onnx/model.onnx`) **and**
  `tokenizer.json`.

### Provisioning the model (one-time, on the build machine)

Place it at `models/bge-small-en-v1.5/` (or point `TERRA_EMBEDDER_SRC` at it).
The dir just needs `model.onnx` (or `onnx/model.onnx`) + `tokenizer.json`.

**Recommended: int8-quantized `model.onnx` (~33 MB)** — keeps the `.dmg` lean and
speeds the onefile re-extract on launch, with minimal retrieval-quality loss:

```sh
pip install "optimum[exporters]" onnx onnxruntime
# 1) export fp32 ONNX (torch is used only at build time — the SHIPPED sidecar
#    stays torch-free; assert_no_torch.sh enforces that in build_dmg.sh):
optimum-cli export onnx --model BAAI/bge-small-en-v1.5 build/bge-fp32/
# 2) dynamic int8 quantization -> models/bge-small-en-v1.5/model.onnx:
mkdir -p models/bge-small-en-v1.5
python - <<'PY'
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("build/bge-fp32/model.onnx",
                 "models/bge-small-en-v1.5/model.onnx",
                 weight_type=QuantType.QInt8)
PY
cp build/bge-fp32/tokenizer.json models/bge-small-en-v1.5/
```

(Or download a pre-quantized ONNX, e.g. an `onnx/model_quantized.onnx`, and
place it as `model.onnx` alongside `tokenizer.json`.)

**fp32 is also fine for v0** — just run step 1 and copy `model.onnx` +
`tokenizer.json` into `models/bge-small-en-v1.5/`. It's ~130 MB and re-extracts
on each launch; the build prints a size hint nudging you toward int8. We don't
overclaim performance, so fp32 is an acceptable, honest default if you prefer
maximal quality.

## Build a release .dmg

```sh
export TERRA_SIGNING_IDENTITY="Developer ID Application: Acme Inc (TEAMID)"
export TERRA_NOTARY_PROFILE=terra-notary   # from `xcrun notarytool store-credentials`
export TERRA_EMBEDDER_SRC=models/bge-small-en-v1.5   # if not at the default path
./scripts/build_dmg.sh                      # → dist/Terra.dmg (signed + notarized)
```

`build_dmg.sh` builds + bundles the sidecar (with the model), then runs
`scripts/assert_no_torch.sh` as a release gate (fails if torch leaked in or the
ONNX runtime is missing), then signs/notarizes and packages the `.dmg`. Without
signing credentials it still produces an unsigned dev build and says so loudly.
See [`../docs/desktop.md`](../docs/desktop.md) §6 for details.
