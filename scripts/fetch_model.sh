#!/usr/bin/env bash
# Fetch Terra's local ONNX embedder (bge-small-en-v1.5, int8 quantized, ~34MB).
#
# Terra bundles only an embedder — never an LLM. The weights are gitignored
# (large and rebuildable), so run this once after cloning, before first start.
# Fully local thereafter; nothing leaves your network at runtime.
set -euo pipefail

DEST="${TERRA_EMBEDDER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models/bge-small-en-v1.5}"
BASE="https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main"

mkdir -p "$DEST"
echo "Fetching bge-small-en-v1.5 (int8) into: $DEST"
curl -fL --retry 3 "$BASE/onnx/model_quantized.onnx" -o "$DEST/model.onnx"
curl -fL --retry 3 "$BASE/tokenizer.json"            -o "$DEST/tokenizer.json"

echo "Done:"
ls -lh "$DEST"
echo
echo "Terra uses this embedder dir by default (override with TERRA_EMBEDDER_DIR=$DEST)."
