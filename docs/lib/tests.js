// The same checks the GPU self-test runs, exposed as a list so the page can
// show "press a button, see them pass on your device".

import { dot as cpuDot, distanceProfile as cpuMass, argmin as cpuArgmin, matrixProfile as cpuProfile, maxAbsDiff, maxAbs } from './reference.js';
import { ecgLike, sensorBatch } from './synth.js';

const rel = (a, b) => (maxAbs(b) > 0 ? maxAbsDiff(a, b) / maxAbs(b) : maxAbsDiff(a, b));

export async function runChecks(gpu) {
  const out = [];
  const add = (name, pass, detail) => out.push({ name, pass: !!pass, detail: String(detail) });

  // 1. sliding dot product
  try {
    const T = ecgLike(4000, 3);
    const Q = T.subarray(0, 100);
    const r = await gpu.dot(T, Q);
    const e = rel(r.out, cpuDot(T, Q));
    add('dot vs float64', e < 1e-4, `err ${e.toExponential(2)}`);
  } catch (e) { add('dot vs float64', false, e.message); }

  // 2. distance profile
  try {
    const T = ecgLike(3000, 5);
    const Q = T.subarray(0, 80);
    const r = await gpu.mass(T, Q, { d: true, mean: true });
    const ref = cpuMass(T, Q);
    const ed = rel(r.d, ref.d);
    add('mass vs reference', ed < 1e-3, `err ${ed.toExponential(2)}`);
  } catch (e) { add('mass vs reference', false, e.message); }

  // 3. constant subsequences
  try {
    const flat = new Float32Array(2000).fill(0.25);
    const r = await gpu.mass(flat, flat.subarray(0, 100), { d: true });
    const ok = Array.from(r.d).every((v) => Math.abs(v) < 1e-6);
    add('constant series gives zero', ok, `d[0]=${r.d[0]}`);
  } catch (e) { add('constant series gives zero', false, e.message); }

  try {
    const m = 100;
    const T = new Float32Array(2000);
    for (let i = 0; i < T.length; i++) T[i] = i < 500 ? 0.3 : Math.sin(i / 10);
    const Q = new Float32Array(m).fill(0.3);
    const r = await gpu.mass(T, Q, { d: true });
    const ok = Math.abs(r.d[1200] - Math.sqrt(m)) < 1e-4;
    add('constant query gives sqrt(m)', ok, `d=${r.d[1200].toFixed(4)} vs ${Math.sqrt(m).toFixed(4)}`);
  } catch (e) { add('constant query gives sqrt(m)', false, e.message); }

  // 4. nearest neighbour
  try {
    const T = ecgLike(5000, 9);
    const Q = T.subarray(0, 120);
    const r = await gpu.nearest(T, Q);
    const a = cpuArgmin(cpuMass(T, Q).d);
    add('nearest neighbour', Math.abs(r.index - a.index) <= 2, `${r.index} vs ${a.index}`);
  } catch (e) { add('nearest neighbour', false, e.message); }

  // 5. batch completeness
  try {
    const series = sensorBatch(4, 3000);
    const r = await gpu.batch(series, [50, 100, 200]);
    const lengthsOk = r.profiles.every((p) => p.d.length === 3000 - p.m + 1);
    add('batch completeness', r.tasks === 12 && lengthsOk, `${r.tasks} tasks`);
  } catch (e) { add('batch completeness', false, e.message); }

  // 6. matrix profile
  try {
    const T = ecgLike(1200, 31);
    const m = 50;
    const r = await gpu.profile(T, m);
    const ref = cpuProfile(T, m);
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
      `err ${(worst / maxAbs(ref.filter(Number.isFinite))).toExponential(2)}`);
    add('matrix profile indices', badIdx === 0, `${badIdx} of ${checked} rows`);
  } catch (e) { add('matrix profile vs reference', false, e.message); }

  // 7. double-float accuracy
  try {
    const T = ecgLike(4000, 41);
    const Q = T.subarray(0, 200);
    const r = await gpu.dotDF(T, Q);
    const ref = cpuDot(T, Q);
    let worst = 0;
    let scale = 0;
    for (let i = 0; i < ref.length; i++) {
      worst = Math.max(worst, Math.abs(r.hi[i] + r.lo[i] - ref[i]));
      scale = Math.max(scale, Math.abs(ref[i]));
    }
    const e = worst / Math.max(1e-30, scale);
    add('double-float vs float64', e < 1e-10, `err ${e.toExponential(2)}`);
  } catch (e) { add('double-float vs float64', false, e.message); }

  return out;
}
