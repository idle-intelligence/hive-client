import init, { Classifier } from '../swarm-classifier/pkg/swarm_classifier.js';

// Pinned Hugging Face revision of the intent classifier. Override with VITE_CLASSIFIER_MODEL_BASE (for example /models).
const DEFAULT_MODEL_BASE = 'https://huggingface.co/idle-intelligence/inference-at-home/resolve/32e198857b22ff8039dcbaf0742ef256f87f5de1/classifiers/intent';

let classifier = null;

self.onmessage = async (e) => {
  const { type, payload } = e.data;

  if (type === 'init') {
    if (classifier) {
      self.postMessage({ type: 'error', error: 'already initialized' });
      return;
    }
    console.log('[classifier-worker] Received init message');
    const initStart = performance.now();

    try {
      // Initialize WASM
      console.log('[classifier-worker] Initializing WASM...');
      const wasmStart = performance.now();
      await init();
      const wasmTime = Math.round(performance.now() - wasmStart);
      console.log(`[classifier-worker] WASM initialized in ${wasmTime}ms`);

      // Fetch model files
      console.log('[classifier-worker] Fetching model files...');
      const fetchStart = performance.now();

      const base = (import.meta.env.VITE_CLASSIFIER_MODEL_BASE || DEFAULT_MODEL_BASE).replace(/\/+$/, '');
      const modelUrl = `${base}/model.safetensors`;
      const configUrl = `${base}/config.json`;
      const tokenizerUrl = `${base}/tokenizer.json`;
      console.log(`[classifier-worker] Model URL: ${modelUrl}`);
      console.log(`[classifier-worker] Config URL: ${configUrl}`);
      console.log(`[classifier-worker] Tokenizer URL: ${tokenizerUrl}`);

      const modelPromise = (async () => {
        const r = await fetch(modelUrl);
        console.log(`[classifier-worker] Model fetch response: status=${r.status}, ok=${r.ok}`);
        if (!r.ok) throw new Error(`Model fetch failed: ${r.status}`);
        const contentLength = parseInt(r.headers.get('content-length') || '0');
        if (contentLength > 0 && r.body) {
          // Stream download with progress
          const reader = r.body.getReader();
          let received = 0;
          const chunks = [];
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
            received += value.length;
            self.postMessage({
              type: 'init-progress',
              progress: received / contentLength,
              text: `Downloading classifier... ${Math.round(received / 1024 / 1024)}MB / ${Math.round(contentLength / 1024 / 1024)}MB`,
            });
          }
          const bytes = new Uint8Array(received);
          let offset = 0;
          for (const chunk of chunks) {
            bytes.set(chunk, offset);
            offset += chunk.length;
          }
          console.log(`[classifier-worker] Model loaded: ${bytes.length} bytes (${(bytes.length / 1024 / 1024).toFixed(2)} MB)`);
          return bytes;
        } else {
          // Fallback: no content-length or no body stream
          const b = await r.arrayBuffer();
          const bytes = new Uint8Array(b);
          console.log(`[classifier-worker] Model loaded: ${bytes.length} bytes (${(bytes.length / 1024 / 1024).toFixed(2)} MB)`);
          return bytes;
        }
      })();

      const configPromise = fetch(configUrl)
        .then(r => {
          console.log(`[classifier-worker] Config fetch response: status=${r.status}, ok=${r.ok}`);
          if (!r.ok) throw new Error(`Config fetch failed: ${r.status}`);
          return r.arrayBuffer();
        })
        .then(b => {
          const bytes = new Uint8Array(b);
          console.log(`[classifier-worker] Config loaded: ${bytes.length} bytes`);
          return bytes;
        });

      const tokenizerPromise = fetch(tokenizerUrl)
        .then(r => {
          console.log(`[classifier-worker] Tokenizer fetch response: status=${r.status}, ok=${r.ok}`);
          if (!r.ok) throw new Error(`Tokenizer fetch failed: ${r.status}`);
          return r.arrayBuffer();
        })
        .then(b => {
          const bytes = new Uint8Array(b);
          console.log(`[classifier-worker] Tokenizer loaded: ${bytes.length} bytes (${(bytes.length / 1024).toFixed(2)} KB)`);
          return bytes;
        });

      const [modelBytes, configBytes, tokenizerBytes] = await Promise.all([
        modelPromise,
        configPromise,
        tokenizerPromise,
      ]);

      const fetchTime = Math.round(performance.now() - fetchStart);
      console.log(`[classifier-worker] All model files loaded in ${fetchTime}ms`);

      // Create classifier
      console.log('[classifier-worker] Creating Classifier instance...');
      const constructStart = performance.now();
      classifier = new Classifier(modelBytes, configBytes, tokenizerBytes);
      const constructTime = Math.round(performance.now() - constructStart);
      console.log(`[classifier-worker] Classifier created in ${constructTime}ms`);

      const totalTime = Math.round(performance.now() - initStart);
      console.log(`[classifier-worker] Classifier ready (total init: ${totalTime}ms)`);

      self.postMessage({ type: 'ready' });
    } catch (err) {
      const totalTime = Math.round(performance.now() - initStart);
      console.error(`[classifier-worker] Init error after ${totalTime}ms:`, err);
      console.error('[classifier-worker] Error stack:', err.stack);
      self.postMessage({ type: 'error', error: err.message });
    }
    return;
  }

  if (type === 'classify') {
    if (!classifier) {
      console.error('[classifier-worker] Classify called but classifier not initialized');
      self.postMessage({
        type: 'error',
        id: payload.id,
        error: 'classifier not initialized'
      });
      return;
    }

    try {
      const textPreview = payload.text.slice(0, 50) + (payload.text.length > 50 ? '...' : '');
      console.log(`[classifier-worker] Classify request (id=${payload.id}): "${textPreview}" (${payload.text.length} chars)`);

      const t0 = performance.now();
      const resultJson = classifier.classify(payload.text);
      const inference_ms = Math.round(performance.now() - t0);
      const result = JSON.parse(resultJson);

      console.log(`[classifier-worker] Classify result (id=${payload.id}, ${inference_ms}ms):`, JSON.stringify(result));

      self.postMessage({
        type: 'result',
        id: payload.id,
        result: {
          ...result,
          inference_ms,
        },
      });
    } catch (err) {
      console.error(`[classifier-worker] Classify error (id=${payload.id}):`, err);
      console.error('[classifier-worker] Error stack:', err.stack);
      self.postMessage({
        type: 'error',
        id: payload.id,
        error: err.message,
      });
    }
    return;
  }

  console.warn('[classifier-worker] Unknown message type:', type);
};
