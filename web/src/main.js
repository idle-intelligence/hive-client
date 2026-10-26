import { detectHardware, extractModelSize } from "./hardware.js?v=2026-10-26-3";
import { createClassifier } from "./classifier.js?v=2026-10-26-3"
import { HUB_URL as BUILT_HUB_URL, CLASSIFIER_MODEL, CLASSIFIER_MODEL_SIZE } from "./config.js?v=2026-10-26-3";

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

// A feed line costs about 2.5 KB in the browser (two DOM nodes and their layout),
// so this keeps the feed near 12 MB, small next to a model tab on a phone.
const MAX_FEED_LINES = 5000;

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
  while (feed.childElementCount > MAX_FEED_LINES) feed.firstElementChild.remove();
  feed.scrollTop = feed.scrollHeight;
}

// --- Hub URL ---
// The hub is HUB_URL from config.js, else this page's own host.
// ?hub= on the page URL is honoured only for a hub on this machine (development):
// a link must not be able to send visitors to someone else's hub.
function resolveHubUrl(query, built, loc) {
  if (query) {
    try {
      const u = new URL(query);
      const local = u.hostname === "localhost" || u.hostname === "127.0.0.1" || u.hostname === "[::1]" || u.hostname.endsWith(".localhost");
      if (local && (u.protocol === "ws:" || u.protocol === "wss:")) return u.href;
    } catch {}
    console.warn("[hive] ignoring ?hub= (only a local hub is allowed):", query);
  }
  if (built) return built;
  return `${loc.protocol === "https:" ? "wss" : "ws"}://${loc.host}/ws`;
}

// --- Storage ---
// localStorage throws when storage is blocked. Without it the page still works,
// with no automatic join.
function storageGet(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function storageSet(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {}
}

// --- Peer ID ---
// The name the hub gives this tab when it registers, new on every connection.
let peerId = null;

// --- State ---
let model = "language model"; // set to the loaded model's name when the worker is ready
const HUB_URL = resolveHubUrl(
  new URLSearchParams(window.location.search).get("hub"),
  BUILT_HUB_URL,
  window.location,
);
let ws = null;
let registered = false;
let capabilities = []; // what this tab registered as
let worker = null;
let workerReady = false;
let workerFailed = false;
let joining = false;
let tokS = 0;
let hardware = null;
let waitingForResponse = false;
let tasksCompleted = 0;
let inferring = false;
const generating = new Set(); // ids of tasks given to the language model worker
let classifyQueue = Promise.resolve(); // one classification at a time
let classifier = null;
let classifierReady = false;
let classifierFailed = false;
let messages = [];

// --- Tab title ---
function updateTitle() {
  if (joining && !workerReady && !workerFailed) {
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
// The name comes from the hub, so the badge is set with textContent.
function updateBadge() {
  const what = workerReady ? (tokS ? `${tokS} tok/s` : "benchmarking...") : "classifier";
  const badge = document.createElement("span");
  badge.className = "badge";
  badge.textContent = `\uD83D\uDFE2 ${peerId} | ${what} | ${tasksCompleted} task${tasksCompleted === 1 ? "" : "s"}`;
  peerArea.replaceChildren(badge);
}

// --- Web Worker (lazy) ---
function initWorker() {
  if (worker) worker.terminate();
  worker = new Worker(new URL("./worker.js?v=2026-10-26-3", import.meta.url), { type: "module" });

  worker.onmessage = (e) => {
    const msg = e.data;

    if (msg.type === "init-progress") {
      progressBar.style.visibility = "visible";
      progressFill.style.width = (msg.progress * 100) + "%";
      const pct = Math.round(msg.progress * 100);
      setPeerArea(`<span class="download">${msg.text || "Loading model..."} ${pct}%</span>`);
      updateTitle();
      return;
    }

    if (msg.type === "init-done") {
      progressBar.style.visibility = "hidden";
      workerReady = true;
      model = msg.model;
      log(`[local] model ready (${msg.backend})`);
      updateTitle();
      register();
      return;
    }

    if (msg.type === "init-error") {
      progressBar.style.visibility = "hidden";
      workerFailed = true;
      setPeerArea(`<span class="err">error: ${msg.error}</span>`);
      log(`[local] model load failed: ${msg.error}`);
      register(); // Joins as a tagger if the classifier is ready
      return;
    }

    if (msg.type === "generate-done") {
      generating.delete(msg.task_id);
      inferring = generating.size > 0;
      if (!tokS) tokS = msg.tok_s;
      tasksCompleted++;
      updateTitle();
      updateBadge();
      sendResult(msg);
      return;
    }

    if (msg.type === "generate-error") {
      generating.delete(msg.task_id);
      inferring = generating.size > 0;
      updateTitle();
      log(`[local] inference error: ${msg.error}`);
      failTask(msg.task_id, msg.error);
      return;
    }
  };

  worker.onerror = (e) => {
    const reason = e.message || "worker error";
    log(`[local] model worker error: ${reason}`);
    for (const id of generating) failTask(id, reason);
    generating.clear();
    inferring = false;
    updateTitle();
  };
}

// --- Join the swarm ---
function joinSwarm() {
  if (joining) return;
  joining = true;
  joinBtn.disabled = true;

  // Start classifier (both paths need it)
  initClassifier();

  // Full drone: classifier + LLM in parallel, on WebGPU or the CPU
  log("[local] loading the language model + classifier...");
  updateTitle();
  initWorker();
  worker.postMessage({ type: "init" });
}

joinBtn.addEventListener("click", joinSwarm);

// --- Classifier (Candle/WASM BERT for message classification) ---
async function initClassifier() {
  console.log("[classifier] initializing");
  if (classifier) classifier.terminate();
  classifier = createClassifier();
  classifier.onProgress = (msg) => {
    progressBar.style.visibility = "visible";
    progressFill.style.width = (msg.progress * 100) + "%";
    const pct = Math.round(msg.progress * 100);
    setPeerArea(`<span class="download">${msg.text || "Loading classifier..."} ${pct}%</span>`);
  };
  try {
    await classifier.ready;
    classifierReady = true;
    // Hide progress bar after download+init
    if (workerReady || workerFailed) {
      progressBar.style.visibility = "hidden";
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

function startHeartbeat() {
  clearInterval(heartbeatInterval);
  heartbeatInterval = setInterval(() => {
    if (ws && ws.readyState === WebSocket.OPEN && registered) {
      ws.send(JSON.stringify({
        type: "heartbeat",
        peer_id: peerId,
        load: 0,
      }));
    }
  }, 15000);
}

function connectHub() {
  // A hidden tab stays out of the swarm; it connects again when it is shown.
  if (document.hidden) return;
  if (ws && (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN)) {
    return;
  }

  ws = new WebSocket(HUB_URL);  // Assign immediately to prevent concurrent connectHub() calls
  const socket = ws;
  setHubStatus("connecting...", "warn");

  ws.onopen = () => {
    reconnectDelay = 1000;
    setHubStatus("connected", "ok");
    log("[local] connected to hub");
    startHeartbeat();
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
    } else if (msg.type === "registered") {
      peerId = msg.peer_id;
      log(`[local] registered as ${peerId} (${capabilities.join(", ")})`);
      updateBadge();
      updateTitle();
    } else if (msg.type === "log") {
      log(msg.line);
    } else if (msg.type === "response") {
      showResponse(msg.text);
    } else if (msg.type === "error") {
      showResponse(msg.text || msg.message || msg.error || "error from hub");
    }
  };

  ws.onclose = () => {
    if (socket !== ws) return; // a connection closed on hiding, already replaced on showing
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

// A tab in the background, or on a phone when another app is open, cannot run
// tasks: it leaves the hub at once and comes back, under a new name, when shown.
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    if (ws) ws.close();
  } else {
    connectHub();
  }
});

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

  // Wait for the model and the classifier to be ready or failed
  if ((!workerReady && !workerFailed) || (!classifierReady && !classifierFailed)) {
    registered = false;  // Reset if not ready
    return;
  }

  // Build capabilities from what's actually ready
  capabilities = [];
  if (classifierReady) capabilities.push("tagger");
  if (workerReady) capabilities.push("answerer");
  if (capabilities.length === 0) {
    registered = false;  // Reset if no capabilities
    return;
  }

  const regModel = workerReady ? model : CLASSIFIER_MODEL;
  const regModelSize = workerReady ? extractModelSize(model) : CLASSIFIER_MODEL_SIZE;

  ws.send(JSON.stringify({
    type: "register",
    model: regModel,
    model_size: regModelSize,
    capabilities,
  }));
  storageSet("hive_was_peer", "1");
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
  generating.add(task.task_id);
  inferring = true;
  updateTitle();
  worker.postMessage({
    type: "generate",
    task_id: task.task_id,
    temperature: task.temperature,
    system: task.system,
    messages: task.messages,
    max_tokens: task.max_tokens,
  });
}

function handleClassifyTask(task) {
  if (!classifierReady) {
    log(`[local] received classify task ${task.task_id} but classifier not ready, ignoring`);
    return;
  }
  log(`[local] classify task ${task.task_id}`);
  classifyQueue = classifyQueue
    .then(() => runClassifyTask(task))
    .catch((err) => log(`[local] classify ${task.task_id} error: ${err.message}`));
}

async function runClassifyTask(task) {
  const result = await classifier.classify(task.text);
  if (!result) {
    log(`[local] classify ${task.task_id} failed (timeout or error)`);
    failTask(task.task_id, "classification timed out or failed");
    return;
  }
  tasksCompleted++;
  updateBadge();
  ws.send(JSON.stringify({
    type: 'result',
    task_id: task.task_id,
    // The hub reads the best cell and its score; the 64 scores would pass its 2000-character limit.
    text: JSON.stringify({ label: result.label, score: result.score }),
    tokens: 0,
    tok_s: 0,
    inference_ms: result.inference_ms || 0,
  }));
  log(`[local] classify ${task.task_id} → ${result.label} (${(result.score * 100).toFixed(0)}%, ${result.inference_ms}ms)`);
}

function failTask(taskId, reason) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({
    type: "task_failed",
    task_id: taskId,
    reason: String(reason).slice(0, 200),
  }));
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
// Protocol limits, the same as the hub's: characters per message, messages of history.
const MAX_MESSAGE_LENGTH = 1000;
const MAX_HISTORY_MESSAGES = 20;

// The history the hub gets: the last messages, each cut to the limit, starting with a user message.
function historyForHub() {
  let recent = messages.slice(-MAX_HISTORY_MESSAGES);
  if (recent[0].role !== "user") recent = recent.slice(1);
  return recent.map(m => ({ role: m.role, content: m.content.slice(0, MAX_MESSAGE_LENGTH) }));
}

async function submitMessage() {
  let text = askInput.value.trim();
  if (!text) return;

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

  // Send message to hub (classification happens server-side via swarm)
  const msg = {
    type: "message",
    text,
    messages: historyForHub(),
  };

  console.log("[message]", `sending to hub (${messages.length} turns)`);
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

// --- Init ---
async function init() {
  updateTitle();
  log("[local] detecting hardware...");
  hardware = await detectHardware();
  log(`[local] ${hardware.cores} cores, ${hardware.memory_gb}GB RAM, gpu: ${hardware.gpu || "none"}, webgpu: ${hardware.webgpu}`);

  if (!hardware.webgpu) {
    log("[local] no WebGPU \u2014 can join, answers on the CPU");
  }

  connectHub();

  if (storageGet("hive_was_peer")) {
    joinSwarm();
  }
}

init();
