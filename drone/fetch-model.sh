#!/usr/bin/env bash
# Download the drone's model into MODEL_DIR (default drone/models): the same
# pinned files as the page's worker, checked against known SHA-256 sums.
set -euo pipefail
cd "$(dirname "$0")"

DEST=${MODEL_DIR:-models}
mkdir -p "$DEST"

# sha256sum on Linux, shasum on macOS.
sha256() { { sha256sum "$1" 2>/dev/null || shasum -a 256 "$1"; } | cut -d' ' -f1; }

fetch() { # url name sha256
  local f="$DEST/$2"
  if [ -f "$f" ] && [ "$(sha256 "$f")" = "$3" ]; then return; fi
  curl -fL -o "$f" "$1"
  [ "$(sha256 "$f")" = "$3" ] || { echo "checksum mismatch: $2" >&2; exit 1; }
}

GGUF=https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/1f03464768bfcc0319fc50da8ff5fb20b6417ba2
TOK=https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/31b70e2e869a7173562077fd711b654946d38674

fetch "$GGUF/SmolLM2-1.7B-Instruct-Q4_0.gguf" SmolLM2-1.7B-Instruct-Q4_0.gguf 99b866e77adee858930244229afa833dbe3372a7bf122905ea506119c6911ae8
fetch "$TOK/tokenizer.json" tokenizer.json 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c
fetch "$TOK/tokenizer_config.json" tokenizer_config.json 4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df
echo "model files in $DEST"
