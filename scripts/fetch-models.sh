#!/usr/bin/env bash
# Put the 8x8 classifier files into web/models/, checked against known SHA-256 sums.
# CLASSIFIER_SRC names where they come from: a folder, or a URL the file names are appended to.
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="${CLASSIFIER_SRC:?set CLASSIFIER_SRC to the folder or URL that holds config.json, tokenizer.json and model.safetensors}"
case "$SRC" in
  http://*|https://*) BASE="${SRC%/}" ;;
  *) BASE="file://$(cd "$SRC" && pwd)" ;;
esac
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
