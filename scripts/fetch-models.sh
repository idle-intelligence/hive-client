#!/usr/bin/env bash
# Download the classifier files into public/models/, pinned to one Hugging Face
# revision and checked against known SHA-256 sums.
set -euo pipefail
cd "$(dirname "$0")/.."

REV=32e198857b22ff8039dcbaf0742ef256f87f5de1
BASE="https://huggingface.co/idle-intelligence/inference-at-home/resolve/$REV/classifiers/intent"
DEST=public/models
mkdir -p "$DEST"

fetch() { # name sha256
  local f="$DEST/$1"
  if [ -f "$f" ] && [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" = "$2" ]; then return; fi
  curl -fsSL -o "$f" "$BASE/$1"
  [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" = "$2" ] || { echo "checksum mismatch: $1" >&2; exit 1; }
}

fetch config.json fe1c7d898647cb81d14620c860f0da1188adbf841b5a3cbcc907c10695acf6f5
fetch tokenizer.json 41b9d12a4c559e4098f30173bc0f76d092c43d7b1f873e7027da45a256f30f87
fetch model.safetensors b8b032153718b286fb992718f3b40e3d320b641501b86cc5ab61f8bfbbb54f1c
