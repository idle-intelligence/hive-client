// Inference worker: SmolLM2-1.7B-Instruct on the lean engine (web/lean/).
//
//   page -> worker:  {type:'init'} | {type:'generate', task_id, temperature, system, messages, max_tokens}
//   worker -> page:  {type:'init-progress', text, progress}
//                    {type:'init-done', backend}
//                    {type:'init-error', error}
//                    {type:'generate-done', task_id, text, tokens, tok_s, inference_ms}
//                    {type:'generate-error', task_id, error}
//
// The backend is picked by capability: WebGPU if an adapter is granted, else
// CPU threads if the page is cross-origin isolated with SharedArrayBuffer and
// more than one hardware thread, else a single CPU thread. If one fails to
// start, the next one is tried.
//
// lean takes text in and gives text out. Each task's messages are rendered
// through the model's chat template here. The engine keeps the KV cache of
// the previous call and reuses its longest common prefix by itself, so tasks
// of the same type in a row skip reading their shared system prompt again.
//
// No top-level await: a module worker with a top-level await can drop
// messages posted before it resolves. self.onmessage is wired first and
// buffers into EARLY until the real handlers are installed.
import { getModel } from "./lib/model-cache.js?v=2026-10-15-9";

const EARLY = [];
self.onmessage = (e) => EARLY.push(e);

// The lean commit in web/lean/COMMIT; it is also the ?v= tag inside the
// threads build's own imports. scripts/ci.sh checks the two agree.
const ENGINE_BUILD = "6a4bb25";
const LEAN_BASE = "../lean";

const HF_GGUF = "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/1f03464768bfcc0319fc50da8ff5fb20b6417ba2";
const HF_BASE = "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/resolve/31b70e2e869a7173562077fd711b654946d38674";
const MODEL = {
  gguf: `${HF_GGUF}/SmolLM2-1.7B-Instruct-Q4_0.gguf`,
  tokenizer: `${HF_BASE}/tokenizer.json`,
  tokenizerCfg: `${HF_BASE}/tokenizer_config.json`,
  cache: "hive-smollm2-1.7b-q4_0-v1",
  maxCtx: 2048,
};

async function capabilities() {
  const caps = {
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
    crossOriginIsolated: self.crossOriginIsolated === true,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    hasAdapter: false,
  };
  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      caps.hasAdapter = !!adapter;
    } catch {
      caps.hasAdapter = false;
    }
  }
  caps.threadsCapable = caps.crossOriginIsolated && caps.sharedArrayBuffer && caps.hardwareConcurrency > 1;
  return caps;
}

let engine = null;
let lean = null; // the loaded wasm module
let chatTemplate = null;

// 'threads' runs the CPU forward pass from the threads build (pkg-mt);
// 'webgpu' and 'single' use the default build (pkg).
async function loadModule(which) {
  if (which === "threads") {
    const mod = await import(`${LEAN_BASE}/pkg-mt/lean.js?v=${ENGINE_BUILD}`);
    await mod.default(`${LEAN_BASE}/pkg-mt/lean_bg.wasm?v=${ENGINE_BUILD}`);
    await mod.initThreadPool(navigator.hardwareConcurrency);
    return mod;
  }
  const mod = await import(`${LEAN_BASE}/pkg/lean.js?v=${ENGINE_BUILD}`);
  await mod.default(`${LEAN_BASE}/pkg/lean_bg.wasm?v=${ENGINE_BUILD}`);
  return mod;
}

async function init() {
  const caps = await capabilities();
  const candidates = [caps.hasAdapter && "webgpu", caps.threadsCapable && "threads", "single"].filter(Boolean);
  console.log(`[worker] lean ${ENGINE_BUILD}, backends to try: ${candidates.join(", ")}`);

  const [ggufBytes, tokenizerBytes, tokenizerCfgBytes] = await getModel(
    [MODEL.gguf, MODEL.tokenizer, MODEL.tokenizerCfg],
    {
      cache: MODEL.cache,
      onProgress: (loaded, total) =>
        self.postMessage({ type: "init-progress", text: "Downloading model...", progress: total ? loaded / total : 0 }),
    }
  );
  const tokenizerJson = new TextDecoder().decode(tokenizerBytes);
  const tokenizerCfgJson = new TextDecoder().decode(tokenizerCfgBytes);

  const skipped = [];
  for (const c of candidates) {
    try {
      self.postMessage({ type: "init-progress", text: `Loading model (${c})...`, progress: 1 });
      const mod = await loadModule(c);
      engine = await mod.Lean.load({ gguf: ggufBytes, tokenizer: tokenizerJson, maxCtx: MODEL.maxCtx, backend: c === "webgpu" ? "webgpu" : "cpu" });
      chatTemplate = mod.ChatTemplate.fromTokenizerConfig(tokenizerCfgJson);
      lean = mod;
      self.postMessage({ type: "init-done", backend: c });
      return;
    } catch (e) {
      skipped.push(`${c}: ${e && e.message ? e.message : e}`);
      engine = null;
    }
  }
  throw new Error(`no backend available (${skipped.join("; ")})`);
}

const GEN_PARAMS = { temperature: 0.7, topK: 40, topP: 0.9, repetitionPenalty: 1.1 };
// A task may carry its own temperature; 0 is greedy, so the same prompt gives the same output.

async function generate(data) {
  if (!engine) {
    self.postMessage({ type: "generate-error", task_id: data.task_id, error: "engine not initialized" });
    return;
  }
  try {
    const prompt = lean.chatRender(
      chatTemplate,
      [{ role: "system", content: data.system || "You are a helpful assistant." }, ...data.messages],
      null,
      true
    );
    const params = { ...GEN_PARAMS, maxNewTokens: Math.min(data.max_tokens || 256, 512) };
    if (typeof data.temperature === "number") params.temperature = data.temperature;
    // Each drone samples differently, so the arbiter has distinct answers to pick from.
    if (params.temperature > 0) params.seed = Math.floor(Math.random() * 2 ** 32);
    const start = performance.now();
    const text = await engine.generate(prompt, params);
    const elapsed = performance.now() - start;
    const tokens = engine.tokenCount(text);
    self.postMessage({
      type: "generate-done",
      task_id: data.task_id,
      text,
      tokens,
      tok_s: Math.round((tokens / (elapsed / 1000)) * 10) / 10,
      inference_ms: Math.round(elapsed),
    });
  } catch (e) {
    self.postMessage({ type: "generate-error", task_id: data.task_id, error: e && e.message ? e.message : String(e) });
  }
}

let initStarted = false;
// One generation at a time: the engine holds one KV cache.
let queue = Promise.resolve();
const handlers = {
  init: () => {
    if (initStarted) {
      self.postMessage({ type: "init-error", error: "already initialized" });
      return;
    }
    initStarted = true;
    init().catch((e) => self.postMessage({ type: "init-error", error: e && e.message ? e.message : String(e) }));
  },
  generate: (msg) => { queue = queue.then(() => generate(msg)); },
};

self.onmessage = (e) => handlers[e.data.type]?.(e.data);
for (const e of EARLY) handlers[e.data.type]?.(e.data);
