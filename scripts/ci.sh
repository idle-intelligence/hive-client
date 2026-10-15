#!/usr/bin/env bash
# Local CI: the steps a hosted workflow would run, from a fresh clone.
# Needs: node >= 20.9, rustup (reads swarm-classifier/rust-toolchain.toml), wasm-pack.
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/fetch-models.sh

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
echo "hive-client: ci ok"
