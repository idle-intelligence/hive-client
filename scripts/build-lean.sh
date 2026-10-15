#!/usr/bin/env bash
# Rebuild the lean inference engine (wasm) into public/lean/ from one pinned
# llm-web commit, and record the files' SHA-256 sums. The built files are
# committed, so a fresh clone needs no Rust nightly to run the page; ci.sh
# only checks the sums. Run this when LEAN_COMMIT changes.
#
# Usage: scripts/build-lean.sh <path to an llm-web git checkout that has LEAN_COMMIT>
# Needs what llm-web's scripts/build.sh needs: wasm-pack, wasm-bindgen-cli at
# the version in llm-web's Cargo.lock, and its pinned nightly with rust-src
# (for the CPU-threads build).
#
# The build tag on every loading URL (?v=) is LEAN_COMMIT: a new commit gives
# new URLs, so browsers never run a cached older engine.
set -euo pipefail
cd "$(dirname "$0")/.."

LEAN_COMMIT=2f381ca
LLM_WEB="${1:?usage: scripts/build-lean.sh <llm-web checkout>}"

SRC=$(mktemp -d)
trap 'rm -rf "$SRC"' EXIT
git -C "$LLM_WEB" archive "$LEAN_COMMIT" | tar -x -C "$SRC"

(cd "$SRC" && ENGINE_BUILD="$LEAN_COMMIT" BUILD_THREADS=1 scripts/build.sh)

rm -rf public/lean
mkdir -p public/lean
cp -R "$SRC/crates/lean/pkg" public/lean/pkg
cp -R "$SRC/crates/lean/pkg-mt" public/lean/pkg-mt
# Only lean.js, lean_bg.wasm and the threads build's worker snippet are loaded.
rm -f public/lean/pkg*/.gitignore public/lean/pkg*/*.d.ts public/lean/pkg/README.md public/lean/pkg/package.json
echo "$LEAN_COMMIT" > public/lean/COMMIT
(cd public/lean && find . -type f ! -name SHA256SUMS | sort | xargs shasum -a 256 > SHA256SUMS)
echo "lean $LEAN_COMMIT built into public/lean"
