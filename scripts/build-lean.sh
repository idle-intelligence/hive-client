#!/usr/bin/env bash
# Build the lean inference engine (wasm) into web/lean/ from one pinned public
# llm-web commit, and record the files' SHA-256 sums. web/lean/ is built, not
# committed; ci.sh runs this script first.
#
# Usage: scripts/build-lean.sh
# Needs git, network access to GitHub, and what llm-web's scripts/build.sh
# needs: wasm-pack, wasm-bindgen-cli at the version in llm-web's Cargo.lock,
# and its pinned nightly with rust-src (for the CPU-threads build).
#
# The build tag on every loading URL (?v=) is the short commit: a new commit
# gives new URLs, so browsers never run a cached older engine.
set -euo pipefail
cd "$(dirname "$0")/.."

LLM_WEB_REPO=https://github.com/idle-intelligence/llm-web
LEAN_COMMIT=6a4bb25b4c8df457c0e7572b6e565060d9505ac8
TAG=${LEAN_COMMIT:0:7}

SRC=$(mktemp -d)
trap 'rm -rf "$SRC"' EXIT
git -C "$SRC" init -q
git -C "$SRC" fetch -q --depth 1 "$LLM_WEB_REPO" "$LEAN_COMMIT"
git -C "$SRC" checkout -q FETCH_HEAD
[ "$(git -C "$SRC" rev-parse HEAD)" = "$LEAN_COMMIT" ]

(cd "$SRC" && ENGINE_BUILD="$TAG" BUILD_THREADS=1 scripts/build.sh)

rm -rf web/lean
mkdir -p web/lean
cp -R "$SRC/crates/lean/pkg" web/lean/pkg
cp -R "$SRC/crates/lean/pkg-mt" web/lean/pkg-mt
# Only lean.js, lean_bg.wasm and the threads build's worker snippet are loaded.
rm -f web/lean/pkg*/.gitignore web/lean/pkg*/*.d.ts web/lean/pkg/README.md web/lean/pkg/package.json
echo "$TAG" > web/lean/COMMIT
(cd web/lean && find . -type f ! -name SHA256SUMS | sort | xargs shasum -a 256 > SHA256SUMS)
echo "lean $TAG built into web/lean"
