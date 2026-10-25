#!/usr/bin/env bash
# Download the 8x8 classifier files into web/models/, pinned to one Hugging Face
# revision (the one web/src/config.js loads) and checked against known SHA-256 sums.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=https://huggingface.co/idle-intelligence/inference-at-home/resolve/aba71068d8c3b1c22c4fc4e3bfdd9f8478b728fc/classifiers/swarm-8x8
DEST=web/models
mkdir -p "$DEST"

fetch() { # name sha256
  local f="$DEST/$1"
  if [ -f "$f" ] && [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" = "$2" ]; then return; fi
  curl -fsSL -o "$f" "$BASE/$1"
  [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" = "$2" ] || { echo "checksum mismatch: $1" >&2; exit 1; }
}

fetch config.json fda9af08dde8c736557b67fc9f50f2018d2a1a79c8a0c841f93d5ddb7e6b20ab
fetch tokenizer.json d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66
fetch model.safetensors 6540f2f5f5af04ea3e2983b56052fb083ed18edd65f10d798c9371d4cfa1f857
