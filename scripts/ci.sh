#!/usr/bin/env bash
# Local CI: the steps a hosted workflow would run, from a fresh clone.
# Needs: python3, rustup (reads swarm-classifier/rust-toolchain.toml), wasm-pack.
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/fetch-models.sh

# The lean engine is committed as built files (scripts/build-lean.sh); check
# them, and that the worker loads them with the same build tag.
(cd web/lean && shasum -a 256 -c --quiet SHA256SUMS)
grep -qF "const ENGINE_BUILD = \"$(cat web/lean/COMMIT)\";" web/src/worker.js

# Unit tests run on the host; the crate's .cargo/config.toml defaults to wasm32.
HOST=$(rustc -vV | sed -n 's/^host: //p')
(cd swarm-classifier && cargo test --locked --target "$HOST")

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
