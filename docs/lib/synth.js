// Deterministic synthetic data so every visitor measures the same workload.

export function rng(seed = 42) {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ECG-like: baseline wander + periodic complex + noise. Value range ~[0, 1.6].
export function ecgLike(n, seed = 42, period = 250) {
  const r = rng(seed);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const phase = (i % period) / period;
    let v = 0.15 * Math.sin((2 * Math.PI * i) / (period * 7));
    v += 1.0 * Math.exp(-Math.pow((phase - 0.2) / 0.02, 2));
    v += -0.25 * Math.exp(-Math.pow((phase - 0.32) / 0.03, 2));
    v += 0.35 * Math.exp(-Math.pow((phase - 0.55) / 0.05, 2));
    v += 0.02 * (r() - 0.5);
    out[i] = v;
  }
  return out;
}

export function randomWalk(n, seed = 7) {
  const r = rng(seed);
  const out = new Float32Array(n);
  let v = 0;
  for (let i = 0; i < n; i++) {
    v += (r() - 0.5) * 0.1;
    out[i] = v + 0.5 * Math.sin(i / 500);
  }
  return out;
}

// A batch of sensor-like signals with distinct periods: the industrial case
// (many tags, one pass).
export function sensorBatch(count, n, seed = 11) {
  const r = rng(seed);
  const out = [];
  for (let k = 0; k < count; k++) {
    const period = 60 + Math.floor(r() * 400);
    const data = new Float32Array(n);
    const phase = r() * Math.PI * 2;
    for (let i = 0; i < n; i++) {
      data[i] = Math.sin((2 * Math.PI * i) / period + phase)
        + 0.4 * Math.sin((2 * Math.PI * i) / (period / 3) + phase * 2)
        + 0.05 * (r() - 0.5);
    }
    out.push({ name: `sensor-${k + 1}`, data });
  }
  return out;
}

export function toF32(values) {
  return values instanceof Float32Array ? values : Float32Array.from(values);
}
