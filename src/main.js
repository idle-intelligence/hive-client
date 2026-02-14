import { detectHardware, extractModelSize } from "./hardware.js";
import { createClassifier } from "./classifier.js";

// --- DOM ---
const hubStatus = document.getElementById("hub-status");
const peerArea = document.getElementById("peer-area");
const joinBtn = document.getElementById("join-btn");
const progressBar = document.getElementById("progress-bar");
const progressFill = progressBar.querySelector(".fill");
const feed = document.getElementById("feed");
const askInput = document.getElementById("ask-input");
const askBtn = document.getElementById("ask-btn");
const newConvBtn = document.getElementById("new-conv-btn");
const convIndicator = document.getElementById("conv-indicator");
const responseBox = document.getElementById("response");
const responseText = responseBox.querySelector(".response-text");

function setHubStatus(text, cls) {
  hubStatus.textContent = text;
  hubStatus.className = cls;
}

function setPeerArea(html) {
  peerArea.innerHTML = html;
}

function updateConvIndicator() {
  const turnCount = Math.floor(messages.length / 2);
  if (turnCount === 0) {
    convIndicator.textContent = "";
  } else {
    convIndicator.textContent = ` | ${turnCount} turn${turnCount === 1 ? "" : "s"}`;
  }
}

function log(line) {
  const span = document.createElement("span");
  span.textContent = line + "\n";
  const cat = line.match(/\[(\w+)/);
  if (cat) span.classList.add("log-" + cat[1]);
  if (peerId && line.includes(peerId)) {
    span.classList.add("mine");
    if (line.includes("[arbiter") && line.includes("picked " + peerId)) {
      span.classList.add("winner");
    }
  }
  feed.appendChild(span);
  feed.scrollTop = feed.scrollHeight;
}

// --- Peer ID ---
function getPeerSuffix() {
  let raw = localStorage.getItem("hive_peer_id");
  if (raw) return raw.replace(/^\w+_/, "");
  const bytes = crypto.getRandomValues(new Uint8Array(6));
  const suffix = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
  localStorage.setItem("hive_peer_id", suffix);
  return suffix;
}

const peerSuffix = getPeerSuffix();
let peerId = null;

// --- State ---
let model = "SmolLM2-1.7B-Instruct-q4f16_1-MLC";
const WS_PROTO = window.location.protocol === "https:" ? "wss" : "ws";
const HUB_URL = `${WS_PROTO}://${window.location.host}/ws`;
let ws = null;
let registered = false;
let worker = null;
let workerReady = false;
let joining = false;
let tokS = 0;
let hardware = null;
let waitingForResponse = false;
let tasksCompleted = 0;
let inferring = false;
let classifier = null;
let classifierReady = false;
let classifierFailed = false;
let messages = [];

// --- Tab title ---
function updateTitle() {
  if (joining && hardware?.webgpu && !workerReady) {
    document.title = "\u23F3 Hive \u2014 loading model...";
  } else if (joining && !classifierReady) {
    document.title = "\u23F3 Hive \u2014 loading classifier...";
  } else if (inferring) {
    document.title = "\u2699\uFE0F Hive \u2014 thinking...";
  } else if (tasksCompleted > 0) {
    document.title = "\u2713 Hive \u2014 " + tasksCompleted + " task" + (tasksCompleted === 1 ? "" : "s");
  } else if (registered) {
    document.title = "\uD83D\uDC1D Hive \u2014 idle";
  } else {
    document.title = "\uD83D\uDC1D Hive";
  }
}

// --- Peer badge ---
function updateBadge() {
  const hasGpu = hardware && hardware.webgpu;
  if (hasGpu) {
    const speed = tokS ? `${tokS} tok/s` : "benchmarking...";
    setPeerArea(`<span class="badge">\uD83D\uDFE2 ${peerId} | ${speed} | ${tasksCompleted} task${tasksCompleted === 1 ? "" : "s"}</span>`);
  } else {
    setPeerArea(`<span class="badge">\uD83D\uDFE2 ${peerId} | classifier | ${tasksCompleted} task${tasksCompleted === 1 ? "" : "s"}</span>`);
  }
}

// --- Web Worker (lazy) ---
function initWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

  worker.onmessage = (e) => {
    const msg = e.data;

    if (msg.type === "init-progress") {
      progressBar.style.display = "block";
      progressFill.style.width = (msg.progress * 100) + "%";
      const pct = Math.round(msg.progress * 100);
      setPeerArea(`<span class="download">${msg.text || "Loading model..."} ${pct}%</span>`);
      updateTitle();
      return;
    }

    if (msg.type === "init-done") {
      progressBar.style.display = "none";
      workerReady = true;
      updateTitle();
      register();
      return;
    }

    if (msg.type === "init-error") {
      progressBar.style.display = "none";
      joining = false;
      joinBtn.disabled = false;
      setPeerArea(`<span class="err">error: ${msg.error}</span>`);
      log(`[local] model load failed: ${msg.error}`);
      return;
    }

    if (msg.type === "generate-done") {
      inferring = false;
      if (!tokS) tokS = msg.tok_s;
      tasksCompleted++;
      updateTitle();
      updateBadge();
      sendResult(msg);
      return;
    }

    if (msg.type === "generate-error") {
      inferring = false;
      updateTitle();
      log(`[local] inference error: ${msg.error}`);
      return;
    }
  };
}

// --- Join the swarm ---
function joinSwarm() {
  if (joining) return;
  joining = true;
  joinBtn.disabled = true;

  // Start classifier (both paths need it)
  initClassifier();

  if (hardware && hardware.webgpu) {
    // Full drone: classifier + LLM in parallel
    model = hardware.f16
      ? "SmolLM2-1.7B-Instruct-q4f16_1-MLC"
      : "SmolLM2-1.7B-Instruct-q4f32_1-MLC";
    log(`[local] loading ${model} + classifier...`);
    updateTitle();
    initWorker();
    worker.postMessage({ type: "init", model });
  } else {
    // Tagger-only: classifier only
    log("[local] loading classifier...");
    updateTitle();
  }
}

joinBtn.addEventListener("click", joinSwarm);

// --- Classifier (Candle/WASM BERT for message classification) ---
async function initClassifier() {
  console.log("[classifier] initializing");
  classifier = createClassifier();
  classifier.onProgress = (msg) => {
    progressBar.style.display = "block";
    progressFill.style.width = (msg.progress * 100) + "%";
    const pct = Math.round(msg.progress * 100);
    setPeerArea(`<span class="download">${msg.text || "Loading classifier..."} ${pct}%</span>`);
  };
  try {
    await classifier.ready;
    classifierReady = true;
    // Hide progress bar after download+init
    if (!hardware?.webgpu || workerReady) {
      progressBar.style.display = "none";
    }
    // Warmup: trigger WASM JIT compilation so first real classify is fast
    const warmup = await classifier.classify("warmup", 10000);
    if (warmup) {
      console.log("[classifier] ready", `warmup: ${warmup.inference_ms}ms`);
      log(`[local] classifier ready (${warmup.inference_ms}ms warmup)`);
    } else {
      console.log("[classifier] ready (warmup timed out)");
      log("[local] classifier ready (warmup slow)");
    }
    register(); // Try to register (will check if all conditions met)
  } catch (err) {
    classifierFailed = true;
    console.error("[classifier] failed:", err);
    log(`[local] classifier failed: ${err.message}`);
    register();  // Try to register without tagger capability
  }
}

// --- WebSocket ---
let reconnectDelay = 1000;
const MAX_RECONNECT_DELAY = 30000;
let heartbeatInterval = null;

function connectHub() {
  if (ws && (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN)) {
    return;
  }

  ws = new WebSocket(HUB_URL);  // Assign immediately to prevent concurrent connectHub() calls
  setHubStatus("connecting...", "warn");

  ws.onopen = () => {
    reconnectDelay = 1000;
    setHubStatus("connected", "ok");
    log("[local] connected to hub");
    if (joining) {
      register(); // Will check classifierReady + workerReady as needed
    }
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
    } else if (msg.type === "response") {
      showResponse(msg.text);
    } else if (msg.type === "error") {
      showResponse(msg.text || msg.message || msg.error || "error from hub");
    }
  };

  ws.onclose = () => {
    registered = false;
    waitingForResponse = false;
    askInput.disabled = false;
    askBtn.disabled = false;
    if (heartbeatInterval !== null) {
      clearInterval(heartbeatInterval);
      heartbeatInterval = null;
    }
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
  if (registered) return;
  registered = true;  // Set immediately to prevent re-entry

  const hasGpu = hardware && hardware.webgpu;

  // Wait for all expected capabilities to resolve
  if (hasGpu) {
    if (!workerReady) {
      registered = false;  // Reset if not ready
      return;
    }
    if (!classifierReady && !classifierFailed) {
      registered = false;  // Reset if not ready
      return;
    }
  } else {
    if (!classifierReady) {
      registered = false;  // Reset if not ready
      return;
    }
  }

  // Build capabilities from what's actually ready
  const capabilities = [];
  if (classifierReady) capabilities.push("tagger");
  if (hasGpu && workerReady) capabilities.push("answerer");
  if (capabilities.length === 0) {
    registered = false;  // Reset if no capabilities
    return;
  }

  // Switch from observer to drone on first registration
  peerId = "drone_" + peerSuffix;

  const regModel = hasGpu && workerReady ? model : "bert-classifier-v3";
  const regModelSize = hasGpu && workerReady ? extractModelSize(model) : "4M";

  ws.send(JSON.stringify({
    type: "register",
    peer_id: peerId,
    model: regModel,
    model_size: regModelSize,
    capabilities,
  }));
  localStorage.setItem("hive_was_peer", "1");
  log(`[local] registered as ${peerId} (${capabilities.join(", ")})`);
  updateBadge();
  updateTitle();
}

// --- Task handling ---
function handleTask(task) {
  if (task.task_type === 'classify') {
    handleClassifyTask(task);
    return;
  }
  // Inference tasks (answer, arbiter, time, etc.)
  if (!workerReady) {
    log(`[local] received task ${task.task_id} but model not ready, ignoring`);
    return;
  }
  log(`[local] received task ${task.task_id}`);
  inferring = true;
  updateTitle();
  worker.postMessage({
    type: "generate",
    task_id: task.task_id,
    system: task.system,
    messages: task.messages,
    max_tokens: task.max_tokens,
  });
}

async function handleClassifyTask(task) {
  if (!classifierReady) {
    log(`[local] received classify task ${task.task_id} but classifier not ready, ignoring`);
    return;
  }
  log(`[local] classify task ${task.task_id}`);
  const text = task.text;
  const result = await classifier.classify(text);
  if (!result) {
    log(`[local] classify ${task.task_id} failed (timeout or error)`);
    return;
  }
  tasksCompleted++;
  updateBadge();
  ws.send(JSON.stringify({
    type: 'result',
    task_id: task.task_id,
    text: JSON.stringify(result),
    tokens: 0,
    tok_s: 0,
    inference_ms: result.inference_ms || 0,
  }));
  log(`[local] classify ${task.task_id} → ${result.label} (${(result.score * 100).toFixed(0)}%, ${result.inference_ms}ms)`);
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

// --- Ask ---
async function submitMessage() {
  let text = askInput.value.trim();
  if (!text) return;

  // Enforce protocol limit: max 1000 characters
  const MAX_MESSAGE_LENGTH = 1000;
  if (text.length > MAX_MESSAGE_LENGTH) {
    text = text.substring(0, MAX_MESSAGE_LENGTH);
    log(`[local] message truncated to ${MAX_MESSAGE_LENGTH} chars`);
  }

  if (!ws || ws.readyState !== WebSocket.OPEN) {
    log("[local] not connected to hub");
    return;
  }

  askInput.value = "";
  waitingForResponse = true;
  askInput.disabled = true;
  askBtn.disabled = true;
  responseText.textContent = "waiting...";
  responseBox.style.display = "block";

  // Append user message to conversation history
  messages.push({ role: "user", content: text });
  updateConvIndicator();

  // Classify message
  let route = undefined;
  let classifyResult = null;
  const MIN_SCORE = 0.6;

  if (classifierReady) {
    classifyResult = await classifier.classify(text);
    if (classifyResult) {
      const { label, score, inference_ms } = classifyResult;
      console.log("[classifier]", `label=${label} score=${score.toFixed(3)} (${inference_ms}ms)`);
      log(`[classifier] "${text}" → ${label} (${(score * 100).toFixed(0)}%, ${inference_ms}ms)`);

      // Use label if score above threshold
      if (score >= MIN_SCORE) {
        route = label;
      } else {
        console.log("[classifier]", `score below threshold (${MIN_SCORE}), defaulting to other`);
        log(`[classifier] "${text}" → ${label} (${(score * 100).toFixed(0)}%, below threshold, defaulting to other)`);
        route = "other";
      }
    } else {
      console.log("[classifier] timeout");
      log("[classifier] timeout, skipping classification");
    }
  } else {
    console.log("[classifier] not ready, skipping classification");
  }

  // Observer gating: if not joined and trying to access swarm, show join prompt
  if (!registered && route === "swarm") {
    log("[local] swarm query blocked — join the swarm to ask about the swarm");
    waitingForResponse = false;
    askInput.disabled = false;
    askBtn.disabled = false;
    responseText.textContent = "Join the swarm to know the swarm.";
    responseBox.style.display = "block";
    askInput.focus();
    return;
  }

  const msg = {
    type: "message",
    text,
    messages: [...messages], // Send full conversation history
  };
  if (route) {
    msg.route = route;
  }
  if (classifyResult) {
    msg.classifier_ms = classifyResult.inference_ms;
    msg.classifier_score = classifyResult.score;
  }

  console.log("[message]", msg.route ? `route=${msg.route}` : "no route", `(${messages.length} turns)`);
  ws.send(JSON.stringify(msg));
}

function showResponse(text) {
  waitingForResponse = false;
  askInput.disabled = false;
  askBtn.disabled = false;
  responseText.textContent = text;
  responseBox.style.display = "block";

  // Append assistant message to conversation history
  messages.push({ role: "assistant", content: text });
  updateConvIndicator();

  askInput.focus();
}

askBtn.addEventListener("click", submitMessage);
askInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") submitMessage();
});

newConvBtn.addEventListener("click", () => {
  messages = [];
  updateConvIndicator();
  responseBox.style.display = "none";
  log("[local] started new conversation");
});

// --- Heartbeat ---
heartbeatInterval = setInterval(() => {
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
  updateTitle();
  log("[local] detecting hardware...");
  hardware = await detectHardware();
  peerId = "observer_" + peerSuffix;
  log(`[local] ${hardware.cores} cores, ${hardware.memory_gb}GB RAM, gpu: ${hardware.gpu || "none"}, webgpu: ${hardware.webgpu}`);

  if (!hardware.webgpu) {
    log("[local] no WebGPU \u2014 can join as tagger");
  }

  connectHub();

  if (localStorage.getItem("hive_was_peer")) {
    joinSwarm();
  }
}

init();
