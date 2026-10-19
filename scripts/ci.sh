#!/usr/bin/env bash
# Local CI: the steps a hosted workflow would run, from a fresh clone.
# Needs: python3, rustup (reads swarm-classifier/ and drone/rust-toolchain.toml), wasm-pack,
# and what scripts/build-lean.sh needs.
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/fetch-models.sh

# The lean engine, built from its pinned public llm-web commit; the worker
# must load it with the same build tag.
./scripts/build-lean.sh
grep -qF "const ENGINE_BUILD = \"$(cat web/lean/COMMIT)\";" web/src/worker.js

# Unit tests run on the host; the crate's .cargo/config.toml defaults to wasm32.
HOST=$(rustc -vV | sed -n 's/^host: //p')
(cd swarm-classifier && cargo test --locked --target "$HOST")

# The native drone runs the same lean commit as the page.
(cd drone && cargo test --locked && cargo clippy --locked --all-targets -- -D warnings)
LEAN_COMMIT=$(sed -n 's/^LEAN_COMMIT=//p' scripts/build-lean.sh)
[ "$(grep -oE 'rev = "[0-9a-f]+"' drone/Cargo.toml | sort -u)" = "rev = \"$LEAN_COMMIT\"" ] || { echo "drone/Cargo.toml does not pin lean at $LEAN_COMMIT" >&2; exit 1; }

# The classifier wasm and its JS glue, next to the page.
(cd swarm-classifier && wasm-pack build --target web --release --out-dir ../web/classifier --out-name swarm_classifier)
rm -f web/classifier/.gitignore

# Every page-owned loading URL carries one build tag; the page's own files
# must not be loaded without it.
TAGS=$(grep -hoE '\?v=[0-9][A-Za-z0-9._-]*' web/index.html web/src/*.js web/src/lib/*.js | sort -u)
[ "$(echo "$TAGS" | wc -l)" -eq 1 ] || { echo "page files use more than one build tag:" >&2; echo "$TAGS" >&2; exit 1; }
if grep -nE "(from ['\"]\.|new URL\(['\"]|src=\"\./)[^'\"]*['\"]" web/index.html web/src/*.js web/src/lib/*.js | grep -v '?v='; then
  echo "a loading URL has no build tag" >&2; exit 1
fi

# Every file the page names must exist where the page looks for it.
python3 -I - <<'PY'
import pathlib, re, sys
web = pathlib.Path("web")
missing = []
def check(base, ref):
    p = (base.parent / ref.split("?")[0]).resolve()
    if not p.is_file():
        missing.append(f"{base}: {ref}")
index = web / "index.html"
for ref in re.findall(r'(?:src|href)="(\.[^"]*)"', index.read_text()):
    check(index, ref)
for js in list(web.glob("src/*.js")) + list(web.glob("src/lib/*.js")):
    text = js.read_text()
    for ref in re.findall(r"from ['\"](\.[^'\"]*)['\"]", text) + re.findall(r"new URL\(['\"](\.[^'\"]*)['\"]", text):
        check(js, ref)
for build in ("pkg", "pkg-mt"):
    for f in ("lean.js", "lean_bg.wasm"):
        check(web / "lean" / "x", f"{build}/{f}")
if missing:
    print("missing files:\n" + "\n".join(missing), file=sys.stderr)
    sys.exit(1)
PY
test -s web/classifier/swarm_classifier_bg.wasm
echo "hive-client: ci ok"
