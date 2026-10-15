import { defineConfig } from "vite";

// Cross-origin isolation lets the lean engine run on CPU threads when there is
// no WebGPU (SharedArrayBuffer). The model files come from huggingface.co,
// which answers CORS requests, so require-corp does not block them.
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig({
  server: {
    host: true,
    port: 5173,
    headers: isolation,
    proxy: {
      "/ws": {
        target: "ws://localhost:8080",
        ws: true,
      },
    },
   allowedHosts: [
     'tunnel.example.invalid'
   ]
  },
  preview: {
    headers: isolation,
  },
});
