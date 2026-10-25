# hive-client

The page of the Hive and the native drone. The Hive is a swarm of small language models running in people's browser tabs: anyone can open this page, watch the swarm work in a log feed, ask it a question, or join it as a drone that answers with a small language model running in the tab. A small classifier, compiled to WebAssembly, files each question under one of 64 topic cells (an 8 by 8 grid) for the hub, so that answers can be filed and retrieved per cell.

The hub lives in the sibling repo, hive-server. You need both to see the Hive work.

## Run it

The page is plain static files in `web/`: no bundler, no npm. You need Rust with the `wasm32-unknown-unknown` target, `wasm-pack`, git and Python 3; building lean also needs what llm-web's `scripts/build.sh` needs (`wasm-bindgen-cli` and a pinned nightly with `rust-src`, listed in `scripts/build-lean.sh`).

```
./scripts/fetch-models.sh                                   # the 8x8 classifier files, pinned and checksummed (web/models/), for the tests and the native drone
./scripts/build-lean.sh                                     # the lean engine, built from a pinned public llm-web commit (web/lean/)
(cd swarm-classifier && wasm-pack build --target web --release --out-dir ../web/classifier --out-name swarm_classifier)
./scripts/serve.py                                          # serves web/ on http://localhost:5173
```

Open `http://localhost:5173/?hub=ws://localhost:8080/ws`. `serve.py` only serves files, with the cross-origin isolation headers the page needs; it does not forward `/ws`. Start hive-server first. A hub on another local port works the same way with `?hub=ws://localhost:PORT/ws` (only a hub on this machine can be chosen this way). Without `?hub=`, the page connects to `HUB_URL` in `web/src/config.js`, and when that is empty to the `/ws` of its own host.

To deploy, publish `web/` on a host that sends the headers in `web/_headers` (Cloudflare Pages reads that file). The page loads the classifier from a pinned Hugging Face revision (`CLASSIFIER_MODEL_BASE` in `web/src/config.js`, the same URL as in `scripts/fetch-models.sh`); `web/models/` is only for local work, leave it out of a deploy.

Every URL the page loads carries a build tag (`?v=...`), and a rebuilt file stays invisible until its tag changes. After changing any file in `web/`, change the tag everywhere: it is the same string in `web/index.html` and `web/src/`. The lean engine files have their own tag, the commit in `web/lean/COMMIT`.

## Native drone

`drone/` is a drone without a browser: a command-line program that does what a page that joined the swarm does, with the single GGUF model in its model directory, on the same lean commit as the page. It also classifies questions, with the classifier files that `scripts/fetch-models.sh` puts in `web/models/` (`../web/models` from `drone/`), and registers as a tagger and an answerer; without those files it only answers. It picks WebGPU (Metal, Vulkan) when the machine has a GPU, else the CPU. SmolLM2-1.7B-Instruct (Q4_0), the default, needs a GPU to answer within the hub's task timeout; a CPU-only box uses Qwen2.5-0.5B-Instruct (Q4_0), as the page does.

```
./drone/fetch-model.sh                                      # smollm2 (default) or qwen05 for CPU-only boxes; pinned, checksummed (drone/models/)
(cd drone && cargo build --release)
(cd drone && HUB_URL=ws://127.0.0.1:8080/ws ./target/release/hive-drone)
```

Settings, all optional, as environment variables: `HUB_URL` (default `ws://127.0.0.1:8080/ws`; plain `ws://` only) and `MODEL_DIR` (default `models`, relative to where it runs; it must hold exactly one `.gguf`, with `tokenizer.json` and `tokenizer_config.json`; the drone registers the model name and size from the file name, so `fetch-model.sh` names the file after the model; `fetch-model.sh` only downloads, so after a switch of model remove the old `.gguf`, else the drone stops and names the files it found). The hub names the drone when it registers, a new name on every connection, and the drone prints it. When the hub goes away the drone connects again every 5 seconds, keeping the model loaded.

## Check it

`scripts/ci.sh` fetches the classifier, builds the lean engine with `scripts/build-lean.sh`, runs the classifier's tests (the comparison with the Python reference runs only when `HIVE_8X8_MODEL_DIR` points at the model files, see README.md), runs the native drone's tests and clippy and checks it pins the same lean commit, builds the classifier's WebAssembly, and checks that the worker loads lean with its commit as build tag, that every loading URL has one build tag, and that every file the page names exists. It must pass before every commit.

## Principles

Read these before you change anything.

1. **Small on purpose.** What looks missing is left out by design: no database, no accounts, no search, no framework, no settings beyond the few listed here. A change does one thing; refactors, renames, reformatting and new dependencies are not part of it. A change comes with tests for the code it touches.
2. **No special cases.** One rule for every message, every peer and every cell. A fix that needs an `if` for one situation is the wrong fix.
3. **The hub stays dumb.** It routes messages, tracks peers, writes and reads files, and broadcasts log lines. It never runs a model and never decides what a drone could decide. If it smells like thinking, it belongs in a drone.
4. **Every job is a task for the swarm.** Answering, judging, classifying, archiving and telling the time are all tasks sent to drones.
5. **Storage is JSONL on disk.** One file per cell. No database, now or later.
6. **JSONL to store, JSON to send, compact YAML to put in prompts.**
7. **Retrieval, not search.** From the question's cell: lines whose tags appear in the question, then the most recent, at most 10. No embeddings, no index.
8. **The swarm's memory adds to the model's knowledge.** It never replaces it.
9. **The public sees the transport, never the words.** The feed shows ids, routing, cells and timings. What a user typed, and the answer they got, go only to that user. Text no user was involved in, like the hive's own time sentence, may be shown.
10. **The page is a log feed.** Watching it should feel like watching infrastructure. Plain HTML and JavaScript: no framework, no components, no chat bubbles.
11. **Drones pick their engine by what the device can do,** never by device name, and nothing is tuned per device.
12. **Simple words** in logs, messages, comments and docs.

## Code

- The page only shows the feed, sends questions and runs tasks. Routing is the hub's job. Models run in Web Workers, never on the main thread.
- Anything that came from the network is shown with `textContent`, never `innerHTML`.
- The classifier is bge-small-en-v1.5 fine-tuned, with two heads (8 domains, 64 subjects) whose product p(domain) times p(subject given domain) scores the 64 cells. Its weights are int8 with one scale per row and are dequantized to f32 at load; it runs in candle on the CPU, in its own Web Worker, and inputs are cut to 128 tokens. A message with no knowledge topic lands in `swarm:other` and is still answered. The page sends the hub the best cell and its score only, because the hub cuts a result at 2,000 characters. English only.
- `web/src/main.js`: the feed, the connection to the hub, joining. `web/src/worker.js`: the language model. `web/src/classifier.js` and `swarm-classifier/`: the classifier. `web/src/config.js`: the hub address and the classifier files' location. `web/lean/`: the lean engine, built by `scripts/build-lean.sh` (not committed). `drone/src/main.rs`: the native drone.
