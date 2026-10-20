#!/usr/bin/env bash
# Download the drone's model into MODEL_DIR (default drone/models): the same
# pinned files as the page's worker, checked against known SHA-256 sums.
# Usage: fetch-model.sh [smollm2|qwen05]   (default smollm2; qwen05 for CPU-only boxes)
# The drone loads the single .gguf in the directory, so other .gguf files there are removed.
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

case "${1:-smollm2}" in
  smollm2)
    GGUF=https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/1f03464768bfcc0319fc50da8ff5fb20b6417ba2
    TOK=https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/31b70e2e869a7173562077fd711b654946d38674
    NAME=SmolLM2-1.7B-Instruct-Q4_0
    SUMS="99b866e77adee858930244229afa833dbe3372a7bf122905ea506119c6911ae8 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c 4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df"
    SRC=$GGUF/SmolLM2-1.7B-Instruct-Q4_0.gguf ;;
  qwen05)
    GGUF=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67
    TOK=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775
    NAME=Qwen2.5-0.5B-Instruct-Q4_0
    SUMS="7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
    SRC=$GGUF/qwen2.5-0.5b-instruct-q4_0.gguf ;;
  *) echo "usage: $0 [smollm2|qwen05]" >&2; exit 1 ;;
esac
set -- $SUMS

# The file is named after the model: the drone registers that name with the hub.
for old in "$DEST"/*.gguf; do
  [ -e "$old" ] && [ "$old" != "$DEST/$NAME.gguf" ] && rm "$old"
done
fetch "$SRC" "$NAME.gguf" "$1"
fetch "$TOK/tokenizer.json" tokenizer.json "$2"
fetch "$TOK/tokenizer_config.json" tokenizer_config.json "$3"
echo "model files in $DEST"
