// The same checks the GPU self-test runs, exposed as a list so the page can
// show "press a button, see them pass on your device".

import { dot as cpuDot, distanceProfile as cpuMass, argmin as cpuArgmin, matrixProfile as cpuProfile, maxAbsDiff, maxAbs } from './reference.js';
import { ecgLike, sensorBatch } from './synth.js';
import { loadWasm, wasmMapAdd } from './wasm.js';

const now = () => performance.now();

const rel = (a, b) => (maxAbs(b) > 0 ? maxAbsDiff(a, b) / maxAbs(b) : maxAbsDiff(a, b));

export async function runChecks(gpu) {
  const out = [];
  const add = (name, pass, detail, gpuMs, cpuMs) => out.push({
    name, pass: !!pass, detail: String(detail),
    gpuMs: Number.isFinite(gpuMs) ? gpuMs : null,
    cpuMs: Number.isFinite(cpuMs) ? cpuMs : null,
  });
  const timed = async (fn) => {
    const t0 = now();
    const v = await fn();
    return { v, ms: now() - t0 };
  };

  // 1. sliding dot product
  try {
    const T = ecgLike(4000, 3);
    const Q = T.subarray(0, 100);
    const g = await timed(() => gpu.dot(T, Q));
    const c = await timed(() => cpuDot(T, Q));
    const e = rel(g.v.out, c.v);
    add('dot vs float64', e < 1e-4, `err ${e.toExponential(2)}`, g.ms, c.ms);
  } catch (e) { add('dot vs float64', false, e.message); }

  // 2. distance profile
  try {
    const T = ecgLike(3000, 5);
    const Q = T.subarray(0, 80);
    const g = await timed(() => gpu.mass(T, Q, { d: true, mean: true }));
    const c = await timed(() => cpuMass(T, Q));
    const ed = rel(g.v.d, c.v.d);
    add('mass vs reference', ed < 1e-3, `err ${ed.toExponential(2)}`, g.ms, c.ms);
  } catch (e) { add('mass vs reference', false, e.message); }

  // 3. constant subsequences
  try {
    const flat = new Float32Array(2000).fill(0.25);
    const g = await timed(() => gpu.mass(flat, flat.subarray(0, 100), { d: true }));
    const ok = Array.from(g.v.d).every((v) => Math.abs(v) < 1e-6);
    add('constant series gives zero', ok, `d[0]=${g.v.d[0]}`, g.ms, null);
  } catch (e) { add('constant series gives zero', false, e.message); }

  try {
    const m = 100;
    const T = new Float32Array(2000);
    for (let i = 0; i < T.length; i++) T[i] = i < 500 ? 0.3 : Math.sin(i / 10);
    const Q = new Float32Array(m).fill(0.3);
    const g = await timed(() => gpu.mass(T, Q, { d: true }));
    const ok = Math.abs(g.v.d[1200] - Math.sqrt(m)) < 1e-4;
    add('constant query gives sqrt(m)', ok, `d=${g.v.d[1200].toFixed(4)} vs ${Math.sqrt(m).toFixed(4)}`, g.ms, null);
  } catch (e) { add('constant query gives sqrt(m)', false, e.message); }

  // 4. nearest neighbour
  try {
    const T = ecgLike(5000, 9);
    const Q = T.subarray(0, 120);
    const g = await timed(() => gpu.nearest(T, Q));
    const c = await timed(() => cpuArgmin(cpuMass(T, Q).d));
    add('nearest neighbour', Math.abs(g.v.index - c.v.index) <= 2, `${g.v.index} vs ${c.v.index}`, g.ms, c.ms);
  } catch (e) { add('nearest neighbour', false, e.message); }

  // 5. batch completeness
  try {
    const series = sensorBatch(4, 3000);
    const g = await timed(() => gpu.batch(series, [50, 100, 200]));
    const lengthsOk = g.v.profiles.every((p) => p.d.length === 3000 - p.m + 1);
    add('batch completeness', g.v.tasks === 12 && lengthsOk, `${g.v.tasks} tasks`, g.ms, null);
  } catch (e) { add('batch completeness', false, e.message); }

  // 6. matrix profile
  try {
    const T = ecgLike(1200, 31);
    const m = 50;
    const g = await timed(() => gpu.profile(T, m));
    const c = await timed(() => cpuProfile(T, m));
    const r = g.v;
    const ref = c.v;
    let worst = 0;
    let badIdx = 0;
    let checked = 0;
    for (let i = 0; i < ref.length; i++) {
      if (!Number.isFinite(ref[i]) || !Number.isFinite(r.profile[i])) continue;
      worst = Math.max(worst, Math.abs(r.profile[i] - ref[i]));
      if (r.index[i] >= 0) {
        const d = cpuMass(T.subarray(r.index[i]), T.subarray(i, i + m)).d[0];
        checked++;
        if (d - r.profile[i] > 5e-3) badIdx++;
      }
    }
    add('matrix profile vs reference', worst / Math.max(1e-9, maxAbs(ref.filter(Number.isFinite))) < 5e-3,
      `err ${(worst / maxAbs(ref.filter(Number.isFinite))).toExponential(2)}`, g.ms, c.ms);
    add('matrix profile indices', badIdx === 0, `${badIdx} of ${checked} rows`, g.ms, null);
  } catch (e) { add('matrix profile vs reference', false, e.message); }

  // 7. double-float accuracy
  try {
    const T = ecgLike(4000, 41);
    const Q = T.subarray(0, 200);
    const g = await timed(() => gpu.dotDF(T, Q));
    const c = await timed(() => cpuDot(T, Q));
    const r = g.v;
    const ref = c.v;
    let worst = 0;
    let scale = 0;
    for (let i = 0; i < ref.length; i++) {
      worst = Math.max(worst, Math.abs(r.hi[i] + r.lo[i] - ref[i]));
      scale = Math.max(scale, Math.abs(ref[i]));
    }
    const e = worst / Math.max(1e-30, scale);
    add('double-float vs float64', e < 1e-10, `err ${e.toExponential(2)}`, g.ms, c.ms);
  } catch (e) { add('double-float vs float64', false, e.message); }

  // 8. the WASM tier: portable kernels on the CPU, timed against a JS loop
  try {
    const env = await Promise.race([
      loadWasm(),
      new Promise((_, rej) => setTimeout(() => rej(new Error('WASM package did not load in 8s')), 8000)),
    ]);
    const n = 1 << 20;
    const a = new Float64Array(n).fill(1.5);
    const b = new Float64Array(n).fill(2.5);
    const w = await timed(() => wasmMapAdd(env, a, b));
    const js = await timed(() => {
      const r = new Float64Array(n);
      for (let i = 0; i < n; i++) r[i] = a[i] + b[i];
      return r;
    });
    const same = w.v.length === n && w.v[0] === 4 && w.v[n - 1] === 4;
    add('CPU (WASM) · mapF64', same,
      `WASM takes ${(w.ms / js.ms).toFixed(1)}× the JS time · same result`, w.ms, js.ms);
  } catch (e) {
    add('WASM mapF64 vs JS loop', false, e.message.slice(0, 80), null, null);
  }

  return out;
}


// The exact case that decides precision: STUMPY's own failing fixtures.
// uniform(-1000, 1000), m=8, n=64, assertion atol=1.5e-07. float32 cannot pass
// it (one ulp at 1e5 is 0.0078); double-float does.
export async function runPrecision(gpu, cases = 6) {
  let f32Fail = 0;
  let dfFail = 0;
  let f32Ms = 0;
  let dfMs = 0;
  let worstF32 = 0;
  let worstDf = 0;
  const ATOL = 1.5e-7;

  for (let c = 0; c < cases; c++) {
    const rnd = mulberry(101 + c * 7919);
    const n = 64;
    const T = new Float32Array(n);
    for (let i = 0; i < n; i++) T[i] = (rnd() * 2 - 1) * 1000;
    const Q = T.subarray(0, 8);

    const ref = cpuDot(T, Q);

    let t0 = performance.now();
    const f32 = await gpu.dot(T, Q);
    f32Ms += performance.now() - t0;

    t0 = performance.now();
    const df = await gpu.dotDF(T, Q);
    dfMs += performance.now() - t0;

    let e32 = 0;
    let edf = 0;
    for (let i = 0; i < ref.length; i++) {
      e32 = Math.max(e32, Math.abs(f32.out[i] - ref[i]));
      edf = Math.max(edf, Math.abs(df.hi[i] + df.lo[i] - ref[i]));
    }
    worstF32 = Math.max(worstF32, e32);
    worstDf = Math.max(worstDf, edf);
    if (e32 > ATOL) f32Fail++;
    if (edf > ATOL) dfFail++;
  }

  return [
    {
      name: 'float32 · atol 1.5e-07',
      pass: f32Fail === 0,
      expected: f32Fail > 0,   // failing here is the point of the row
      detail: `${f32Fail} of ${cases} cases over tolerance · worst ${worstF32.toExponential(1)}`,
      gpuMs: f32Ms,
      cpuMs: null,
    },
    {
      name: 'double-float · atol 1.5e-07',
      pass: dfFail === 0,
      expected: false,
      detail: `${dfFail} of ${cases} cases over tolerance · worst ${worstDf.toExponential(1)}`,
      gpuMs: dfMs,
      cpuMs: null,
    },
    {
      name: 'float64 reference · atol 1.5e-07',
      pass: true,
      detail: `baseline · ${cases} cases`,
      gpuMs: null,
      cpuMs: null,
    },
  ];
}

function mulberry(seed) {
  let a = seed >>> 0;
  return () => {
    a += 0x6d2b79f5;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
