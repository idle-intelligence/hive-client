// Model download and Cache API storage, in a page or a Worker. Started from
// trucs.ai's lib/model-cache.js (github.com/idle-intelligence/trucs.ai,
// commit 920fbd93a774595dda2b15ae50cc1d0e06c34ef6); this copy downloads
// each file in pieces, so it differs from that one.
//
// Each file is fetched in fixed-size pieces with HTTP Range requests, and
// each piece is stored in the cache as soon as it arrives. A download that
// stops (a tab sent to the background, a lost connection) starts again from
// the first piece that is not in the cache. Only one piece is held in memory
// while downloading; the file's bytes are put together once, at the end,
// into a single buffer of the size the server gave for the file.
//
// The versioned-cache-name-with-eviction pattern is from astres/terrain-cache.js
// (github.com/idle-intelligence/trucs.ai, origin/main), generalized to any
// prefix-vN cache name.

const PIECE_BYTES = 32 * 1024 * 1024;

// Evict any other cache whose name shares `cacheName`'s "<prefix>-vN"
// convention but has a different version, so re-bumping the version number
// doesn't leave the old files on disk forever. A name with no "-vN" suffix
// is left alone (nothing to evict against).
async function evictOldVersions(cacheName) {
  const m = cacheName.match(/^(.*)-v\d+$/);
  if (!m) return;
  const prefix = m[1] + '-';
  try {
    const keys = await caches.keys();
    await Promise.all(
      keys.filter((k) => k.startsWith(prefix) && k !== cacheName).map((k) => caches.delete(k))
    );
  } catch (_) {
    // Best effort: eviction failing is not a reason to fail the load.
  }
}

async function estimateMb() {
  try {
    const { quota, usage } = await navigator.storage.estimate();
    return { quotaMb: Math.round(quota / 1e6), usageMb: Math.round(usage / 1e6) };
  } catch (_) {
    return null;
  }
}

// The cache key of piece `i` of `url`. The Cache API ignores URL fragments,
// so the piece number goes in the query.
function pieceKey(url, i) {
  return `${url}${url.includes('?') ? '&' : '?'}piece=${i}`;
}

// "bytes 0-33554431/993874912" -> the file's size, 993874912.
function sizeFromContentRange(value) {
  const m = /\/(\d+)$/.exec(value || '');
  if (!m) throw new Error(`no file size in Content-Range "${value}"`);
  return Number(m[1]);
}

// Downloads bytes [start, start + length) of `url` (length may be larger than
// what is left of the file). Returns the bytes and the response's
// Content-Range, which also states the whole file's size.
async function fetchPiece(url, start, length, onBytes) {
  const r = await fetch(url, { headers: { Range: `bytes=${start}-${start + length - 1}` } });
  if (r.status !== 206) throw new Error(`GET ${url} bytes ${start}-: ${r.status}, expected 206`);
  const contentRange = r.headers.get('content-range');
  const size = sizeFromContentRange(contentRange);
  const bytes = new Uint8Array(Math.min(length, size - start));
  const reader = r.body.getReader();
  let off = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (off + value.length > bytes.length) throw new Error(`GET ${url}: piece at ${start} longer than ${bytes.length} bytes`);
    bytes.set(value, off);
    off += value.length;
    onBytes(off);
  }
  if (off !== bytes.length) throw new Error(`GET ${url}: piece at ${start} has ${off} of ${bytes.length} bytes`);
  return { bytes, contentRange };
}

// Asked at most once per page/worker lifetime (navigator.storage.persist()
// itself is idempotent, but there's no reason to call it more than once).
let persistAsked = false;

// getModel(urls, { cache, onProgress, onFile, onStatus })
//
// - urls: the model's files as they exist on the server, in order. The
//   server must answer Range requests (Hugging Face does).
// - cache: a versioned cache name, e.g. 'qwen2.5-0.5b-instruct-gguf-v1'.
//   Bump the version when the files at those URLs change; the old version's
//   cache is evicted automatically. Omit to skip caching (network only).
// - onProgress(loaded, total): bytes loaded vs. total, summed across every
//   file in this call. `total` only includes files whose size is known so
//   far, so it can grow as later files start.
// - onFile(i, bytes): called as each file's bytes become available, in
//   `urls` order.
// - onStatus(message): called at most once, only if storage failed (cache
//   open or a cache.put), with one plain sentence naming the reason and the
//   current storage quota/usage. The downloaded bytes are still returned
//   either way: a storage failure never breaks the caller, it just means a
//   re-download next time.
//
// Returns a Promise of the files' bytes (Uint8Array[]), in `urls` order.
export async function getModel(urls, opts = {}) {
  const { cache: cacheName, onProgress = () => {}, onFile = () => {}, onStatus = () => {} } = opts;

  let cache = null;
  let storageFailure = null;
  if (cacheName) {
    try {
      cache = await caches.open(cacheName);
      await evictOldVersions(cacheName);
    } catch (err) {
      cache = null;
      storageFailure = err;
    }
  }

  const sizes = new Array(urls.length).fill(0);
  const loaded = new Array(urls.length).fill(0);
  const report = () => onProgress(loaded.reduce((a, b) => a + b, 0), sizes.reduce((a, b) => a + b, 0));

  const match = async (key) => {
    if (!cache) return null;
    try { return (await cache.match(key)) || null; } catch (_) { return null; }
  };

  // Every piece of every file in the cache, downloading the missing ones;
  // a piece the cache could not take is kept in memory instead.
  const kept = urls.map(() => []);
  for (let f = 0; f < urls.length; f++) {
    const url = urls[f];
    let size = null;
    for (let i = 0; size === null || i * PIECE_BYTES < size; i++) {
      const hit = await match(pieceKey(url, i));
      if (hit) {
        if (size === null) size = sizeFromContentRange(hit.headers.get('content-range'));
        sizes[f] = size;
        loaded[f] = Math.min((i + 1) * PIECE_BYTES, size);
        report();
        continue;
      }
      if (!persistAsked) {
        persistAsked = true;
        try { await navigator.storage.persist(); } catch (_) { /* best effort */ }
      }
      const start = i * PIECE_BYTES;
      const { bytes, contentRange } = await fetchPiece(url, start, PIECE_BYTES, (n) => {
        loaded[f] = start + n;
        report();
      });
      size = sizeFromContentRange(contentRange);
      sizes[f] = size;
      report();
      let stored = false;
      if (cache) {
        try {
          await cache.put(pieceKey(url, i), new Response(bytes, {
            headers: { 'Content-Type': 'application/octet-stream', 'Content-Range': contentRange },
          }));
          stored = true;
        } catch (err) {
          if (!storageFailure) storageFailure = err;
        }
      }
      if (!stored) kept[f][i] = bytes;
    }
  }

  // Each file put together once, in one buffer of the file's size. A cached
  // piece is read as a stream straight into that buffer: reading it whole
  // first (Response.arrayBuffer) left about as much memory again in use.
  const results = [];
  for (let f = 0; f < urls.length; f++) {
    const bytes = new Uint8Array(sizes[f]);
    for (let i = 0; i * PIECE_BYTES < sizes[f]; i++) {
      const start = i * PIECE_BYTES;
      const end = Math.min(start + PIECE_BYTES, sizes[f]);
      let off = start;
      if (kept[f][i]) {
        bytes.set(kept[f][i], start);
        off += kept[f][i].length;
        kept[f][i] = undefined;
      } else {
        const hit = await match(pieceKey(urls[f], i));
        if (hit) {
          const reader = hit.body.getReader();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            if (off + value.length > end) throw new Error(`piece ${i} of ${urls[f]} is longer than ${end - start} bytes`);
            bytes.set(value, off);
            off += value.length;
          }
        } else {
          // The browser has dropped it from the cache since (it can clear a full origin): download it again.
          const { bytes: piece } = await fetchPiece(urls[f], start, PIECE_BYTES, () => {});
          bytes.set(piece, start);
          off += piece.length;
        }
      }
      if (off !== end) throw new Error(`piece ${i} of ${urls[f]} has ${off - start} of ${end - start} bytes`);
    }
    onFile(f, bytes);
    results.push(bytes);
  }

  if (storageFailure) {
    const est = await estimateMb();
    const reason = storageFailure.name || String(storageFailure);
    const quotaText = est ? `, ${est.usageMb} of ${est.quotaMb} MB used` : '';
    onStatus(`couldn't store the model (${reason}${quotaText}); it will download again next time`);
  }

  return results;
}
