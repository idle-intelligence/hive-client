import { CreateMLCEngine } from "@mlc-ai/web-llm";

const MODEL = "SmolLM2-1.7B-Instruct-q4f16_1-MLC";

let engine = null;

self.onmessage = async (e) => {
  const { type, ...data } = e.data;

  if (type === "init") {
    try {
      engine = await CreateMLCEngine(MODEL, {
        initProgressCallback: (progress) => {
          self.postMessage({
            type: "init-progress",
            text: progress.text,
            progress: progress.progress,
          });
        },
      });
      self.postMessage({ type: "init-done" });
    } catch (err) {
      self.postMessage({ type: "init-error", error: err.message });
    }
    return;
  }

  if (type === "generate") {
    if (!engine) {
      self.postMessage({
        type: "generate-error",
        task_id: data.task_id,
        error: "engine not initialized",
      });
      return;
    }

    try {
      const start = performance.now();
      const reply = await engine.chat.completions.create({
        messages: [
          { role: "system", content: data.system || "You are a helpful assistant." },
          { role: "user", content: data.prompt },
        ],
        max_tokens: data.max_tokens || 256,
      });
      const elapsed = performance.now() - start;

      const text = reply.choices[0].message.content;
      const tokens = reply.usage.completion_tokens;
      const tok_s = tokens / (elapsed / 1000);

      self.postMessage({
        type: "generate-done",
        task_id: data.task_id,
        text,
        tokens,
        tok_s: Math.round(tok_s * 10) / 10,
        inference_ms: Math.round(elapsed),
      });
    } catch (err) {
      self.postMessage({
        type: "generate-error",
        task_id: data.task_id,
        error: err.message,
      });
    }
    return;
  }
};
