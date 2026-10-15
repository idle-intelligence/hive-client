#!/usr/bin/env bash
# Local CI: the steps a hosted workflow would run, from a fresh clone.
# Needs: node >= 20.9, rustup (reads swarm-classifier/rust-toolchain.toml), wasm-pack.
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/fetch-models.sh

# The lean engine is committed as built files (scripts/build-lean.sh); check
# them, and that the worker loads them with the same build tag.
(cd public/lean && shasum -a 256 -c --quiet SHA256SUMS)
grep -qF "const ENGINE_BUILD = \"$(cat public/lean/COMMIT)\";" src/worker.js

# Unit tests run on the host; the crate's .cargo/config.toml defaults to wasm32.
HOST=$(rustc -vV | sed -n 's/^host: //p')
(cd swarm-classifier && cargo test --locked --target "$HOST")

# The classifier wasm and its JS glue (public/models/ is already in place).
(cd swarm-classifier && wasm-pack build --target web --release)

npm ci
npm run build

# vite does not fail on a missing classifier import, so check the output.
test -s dist/models/model.safetensors
ls dist/assets/swarm_classifier_bg-*.wasm >/dev/null
test -s dist/lean/pkg/lean_bg.wasm
test -s dist/lean/pkg-mt/lean_bg.wasm
echo "hive-client: ci ok"
