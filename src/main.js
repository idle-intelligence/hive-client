import { detectHardware, assignTier } from "./hardware.js";

// --- DOM ---
const modelStatus = document.getElementById("model-status");
const hubStatus = document.getElementById("hub-status");
const progressBar = document.getElementById("progress-bar");
const progressFill = progressBar.querySelector(".fill");
const feed = document.getElementById("feed");

function setModelStatus(text, cls) {
  modelStatus.textContent = text;
  modelStatus.className = cls;
}

function setHubStatus(text, cls) {
  hubStatus.textContent = text;
  hubStatus.className = cls;
}

function log(line) {
  feed.textContent += line + "\n";
  feed.scrollTop = feed.scrollHeight;
}

// --- Peer ID ---
function getPeerId() {
  let id = localStorage.getItem("hive_peer_id");
  if (!id) {
    id = "peer_" + crypto.randomUUID().slice(0, 12);
    localStorage.setItem("hive_peer_id", id);
  }
  return id;
}

const peerId = getPeerId();

// --- State ---
const MODEL = "SmolLM2-1.7B-Instruct-q4f16_1-MLC";
const HUB_URL = "ws://localhost:8080";
let ws = null;
let registered = false;
let workerReady = false;
let benchmarkTokS = 0;
let hardware = null;
let tier = "worker";

// --- Web Worker ---
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

worker.onmessage = (e) => {
  const msg = e.data;

  if (msg.type === "init-progress") {
    progressBar.style.display = "block";
    progressFill.style.width = (msg.progress * 100) + "%";
    setModelStatus(msg.text, "warn");
    return;
  }

  if (msg.type === "init-done") {
    progressBar.style.display = "none";
    setModelStatus("ready", "ok");
    workerReady = true;
    runBenchmark();
    return;
  }

  if (msg.type === "init-error") {
    setModelStatus("error: " + msg.error, "err");
    return;
  }

  if (msg.type === "generate-done") {
    if (msg.task_id === "__benchmark__") {
      benchmarkTokS = msg.tok_s;
      log(`[local] benchmark: ${msg.tok_s} tok/s`);
      connectHub();
      return;
    }
    sendResult(msg);
    return;
  }

  if (msg.type === "generate-error") {
    log(`[local] inference error: ${msg.error}`);
    return;
  }
};

// --- Benchmark ---
function runBenchmark() {
  log("[local] running benchmark...");
  worker.postMessage({
    type: "generate",
    task_id: "__benchmark__",
    system: "You are a helpful assistant.",
    prompt: "What is 2+2?",
    max_tokens: 32,
  });
}

// --- WebSocket ---
let reconnectDelay = 1000;
const MAX_RECONNECT_DELAY = 30000;

function connectHub() {
  if (ws && (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN)) {
    return;
  }

  setHubStatus("connecting...", "warn");
  ws = new WebSocket(HUB_URL);

  ws.onopen = () => {
    reconnectDelay = 1000;
    setHubStatus("connected", "ok");
    log("[local] connected to hub");
    register();
  };

  ws.onmessage = (e) => {
    let msg;
    try {
      msg = JSON.parse(e.data);
    } catch {
      return;
    }

    if (msg.type === "task") {
      handleTask(msg);
    } else if (msg.type === "log") {
      log(msg.line);
    }
  };

  ws.onclose = () => {
    registered = false;
    setHubStatus("disconnected", "err");
    scheduleReconnect();
  };

  ws.onerror = () => {
    // onclose will fire after this
  };
}

function scheduleReconnect() {
  const jitter = Math.random() * 0.5 + 0.75; // 0.75-1.25
  const delay = Math.min(reconnectDelay * jitter, MAX_RECONNECT_DELAY);
  log(`[local] reconnecting in ${Math.round(delay / 1000)}s...`);
  setTimeout(connectHub, delay);
  reconnectDelay = Math.min(reconnectDelay * 2, MAX_RECONNECT_DELAY);
}

function register() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({
    type: "register",
    peer_id: peerId,
    tier,
    model: MODEL,
    tok_s: benchmarkTokS,
  }));
  registered = true;
  log(`[local] registered as ${peerId} (${tier}, ${benchmarkTokS} tok/s)`);
}

// --- Task handling ---
function handleTask(task) {
  if (!workerReady) {
    log(`[local] received task ${task.task_id} but model not ready, ignoring`);
    return;
  }
  log(`[local] received task ${task.task_id}`);
  worker.postMessage({
    type: "generate",
    task_id: task.task_id,
    system: task.system,
    prompt: task.prompt,
    max_tokens: task.max_tokens,
  });
}

function sendResult(result) {
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    log(`[local] completed task ${result.task_id} but hub disconnected`);
    return;
  }
  ws.send(JSON.stringify({
    type: "result",
    task_id: result.task_id,
    text: result.text,
    tok_s: result.tok_s,
    tokens: result.tokens,
    inference_ms: result.inference_ms,
  }));
  log(`[local] sent result for ${result.task_id} (${result.tokens} tok, ${result.tok_s} tok/s)`);
}

// --- Heartbeat ---
setInterval(() => {
  if (ws && ws.readyState === WebSocket.OPEN && registered) {
    ws.send(JSON.stringify({
      type: "heartbeat",
      peer_id: peerId,
      load: 0,
    }));
  }
}, 15000);

// --- Init ---
async function init() {
  log("[local] detecting hardware...");
  hardware = await detectHardware();
  tier = assignTier(hardware);
  log(`[local] ${hardware.cores} cores, ${hardware.memory_gb}GB RAM, gpu: ${hardware.gpu || "none"}, webgpu: ${hardware.webgpu}, tier: ${tier}`);

  if (!hardware.webgpu) {
    setModelStatus("WebGPU not available", "err");
    log("[local] WebGPU not available — cannot load model");
    return;
  }

  log("[local] loading model...");
  setModelStatus("loading...", "warn");
  worker.postMessage({ type: "init" });
}

init();
