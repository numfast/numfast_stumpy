// The WASM tier of NumFast, loaded from the npm package at runtime.
// It is a different surface from the WebGPU kernels: portable kernels executed
// on the CPU. Shown so the page can compare both paths on the same machine.

const VERSION = '0.2.1';
const BASE = `https://cdn.jsdelivr.net/npm/@numfast/kernels@${VERSION}/dist`;

let cached = null;

export async function loadWasm() {
  if (cached) return cached;
  const mod = await import(`${BASE}/index.browser.js`);
  const bytes = await (await fetch(`${BASE}/numfast_native.wasm`)).arrayBuffer();
  const bridge = await mod.loadBridge(bytes);
  cached = { mod, bridge, version: VERSION, exports: mod.TOTAL_EXPORTS };
  return cached;
}

export function wasmInfo() {
  return cached ? { version: cached.version, exports: cached.exports } : null;
}

// Elementwise f64 map: the same call returns a new array, so timing it is fair.
export function wasmMapAdd(env, a, b) {
  return env.mod.mapF64(env.bridge, a, b, 'add');
}
