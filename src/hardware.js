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
      }
    } catch (_) {
      // WebGPU not available
    }
  }

  return profile;
}

export function assignTier(profile) {
  if (!profile.webgpu) return null;
  if (profile.cores >= 10 && profile.memory_gb >= 8) return "overlord";
  return "drone";
}
