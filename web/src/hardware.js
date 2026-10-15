export async function detectHardware() {
  const profile = {
    cores: navigator.hardwareConcurrency || 4,
    memory_gb: navigator.deviceMemory || 4,
    gpu: null,
    webgpu: false,
  };

  if (navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        profile.webgpu = true;
        profile.f16 = adapter.features.has("shader-f16");
        const info = await adapter.requestAdapterInfo();
        profile.gpu = `${info.vendor} ${info.description}`.trim();
        profile.gpu_memory_mb = Math.round(adapter.limits.maxBufferSize / (1024 * 1024));
      }
    } catch (_) {
      // WebGPU not available
    }
  }

  return profile;
}

export function extractModelSize(modelId) {
  const m = modelId.match(/(\d+\.?\d*[BM])/);
  return m ? m[1] : null;
}
