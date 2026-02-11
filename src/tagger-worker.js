import { CreateMLCEngine } from "@mlc-ai/web-llm";

const TAGGER_PROMPT = `You are a classifier. You MUST answer with one word only.
Classify the question as "swarm" or "general".
swarm = about this AI swarm, peers, nodes, status, performance
general = everything else
You are a classifier. You MUST answer with one word only.`;

let engine = null;

self.onmessage = async (e) => {
  const { type, ...data } = e.data;

  if (type === "init") {
    try {
      engine = await CreateMLCEngine(data.model, {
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

  if (type === "classify") {
    if (!engine) {
      self.postMessage({ type: "classify-result", route: "general", id: data.id });
      return;
    }

    try {
      const t0 = performance.now();
      const result = await engine.chat.completions.create({
        messages: [
          { role: "system", content: TAGGER_PROMPT },
          { role: "user", content: data.text },
        ],
        max_tokens: 1,
      });
      const inference_ms = Math.round(performance.now() - t0);
      const raw = result.choices[0].message.content;
      const tokens = result.usage?.completion_tokens ?? 0;
      const lower = raw.trim().toLowerCase();
      const route = lower.includes("swarm") || lower === "s" ? "swarm" : "general";
      console.log("[tagger-worker] raw output:", raw, "→ route:", route);
      self.postMessage({ type: "classify-result", route, tokens, inference_ms, raw, id: data.id });
    } catch (err) {
      self.postMessage({ type: "classify-result", route: "general", tokens: 0, inference_ms: 0, raw: "", id: data.id });
    }
    return;
  }
};
