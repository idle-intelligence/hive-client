/**
 * Create a classifier instance that runs in a Web Worker.
 * Returns { ready, classify(text), terminate(), onProgress }.
 */
export function createClassifier() {
  console.log('[classifier] Creating classifier worker...');
  const workerUrl = new URL('./classifier-worker.js', import.meta.url);
  console.log('[classifier] Worker URL:', workerUrl.href);

  const worker = new Worker(workerUrl, { type: 'module' });
  console.log('[classifier] Worker created');

  let readyResolve;
  let readyReject;
  const ready = new Promise((resolve, reject) => {
    readyResolve = resolve;
    readyReject = reject;
  });

  const pending = new Map();
  let nextId = 0;
  const initStart = performance.now();
  let progressCallback = null;

  worker.onmessage = (e) => {
    const { type, id, result, error } = e.data;

    if (type === 'init-progress') {
      if (progressCallback) progressCallback(e.data);
      return;
    }

    console.log(`[classifier] Received message: type=${type}, id=${id}`);

    if (type === 'ready') {
      const initTime = Math.round(performance.now() - initStart);
      console.log(`[classifier] Worker ready (init took ${initTime}ms)`);
      readyResolve();
      return;
    }

    if (type === 'error' && id === undefined) {
      // Init error
      const initTime = Math.round(performance.now() - initStart);
      console.error(`[classifier] Init error after ${initTime}ms:`, error);
      readyReject(new Error(error));
      return;
    }

    if (type === 'result') {
      const handler = pending.get(id);
      if (handler) {
        const roundTrip = Math.round(performance.now() - handler.startTime);
        console.log(`[classifier] Result for id=${id} (round-trip: ${roundTrip}ms):`, result);
        handler.resolve(result);
        pending.delete(id);
      } else {
        console.warn(`[classifier] Result for unknown id=${id}`);
      }
      return;
    }

    if (type === 'error') {
      const handler = pending.get(id);
      if (handler) {
        const roundTrip = Math.round(performance.now() - handler.startTime);
        console.error(`[classifier] Error for id=${id} (after ${roundTrip}ms):`, error);
        handler.reject(new Error(error));
        pending.delete(id);
      } else {
        console.warn(`[classifier] Error for unknown id=${id}:`, error);
      }
      return;
    }

    console.warn('[classifier] Unknown message type:', type);
  };

  worker.onerror = (err) => {
    console.error('[classifier] Worker error event:', err);
    console.error('[classifier] Error details:', {
      message: err.message,
      filename: err.filename,
      lineno: err.lineno,
      colno: err.colno,
    });
    readyReject(err);
  };

  // Kick off initialization
  console.log('[classifier] Sending init message to worker...');
  worker.postMessage({ type: 'init' });

  return {
    ready,
    /** Set a callback for download progress: fn({progress, text}) */
    set onProgress(fn) { progressCallback = fn; },
    /**
     * Classify text. Returns { scores, label, score, inference_ms } or null on timeout.
     * @param {string} text - The text to classify
     * @param {number} timeout - Timeout in ms (default 2000)
     * @returns {Promise<object|null>}
     */
    classify(text, timeout = 2000) {
      const id = nextId++;

      // M5: Truncate text to protocol limit (1000 chars)
      if (text.length > 1000) {
        text = text.slice(0, 1000);
      }

      console.log(`[classifier] classify() called: id=${id}, text_length=${text.length}, timeout=${timeout}ms`);

      // m11: Limit concurrent classify calls
      if (pending.size >= 10) {
        console.warn(`[classifier] Too many pending classify calls (${pending.size}), rejecting id=${id}`);
        return Promise.resolve(null);
      }

      return new Promise((resolve) => {
        const startTime = performance.now();
        const timer = setTimeout(() => {
          const elapsed = Math.round(performance.now() - startTime);
          console.warn(`[classifier] Timeout for id=${id} after ${elapsed}ms (limit: ${timeout}ms)`);
          pending.delete(id);
          resolve(null); // Timeout → null
        }, timeout);

        pending.set(id, {
          startTime,
          resolve: (result) => {
            clearTimeout(timer);
            resolve(result);
          },
          reject: (error) => {
            clearTimeout(timer);
            console.error('[classifier] Classification error:', error);
            resolve(null); // Error → null
          },
        });

        console.log(`[classifier] Posting classify message: id=${id}`);
        worker.postMessage({ type: 'classify', payload: { id, text } });
      });
    },
    terminate() {
      console.log('[classifier] Terminating worker');
      worker.terminate();
    },
  };
}
