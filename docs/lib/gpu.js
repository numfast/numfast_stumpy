// WebGPU context and runners.
// One WGSL kernel is shared with the Python extension; only the host code
// differs. Everything runs on the visitor's device: no upload, no server.

import { BLOCK, CMAX, DOT_WGSL, DOT_DF_WGSL, MASS_WGSL, FIN_WGSL, ARGMIN_WGSL, STUMP_WGSL, STUMP_REDUCE_WGSL } from './wgsl.js';

const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
const UNIFORM = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

const nchunksOf = (m) => Math.max(1, Math.ceil(m / CMAX));

function buf(device, bytes, usage = STORAGE) {
  return device.createBuffer({ size: Math.max(4, Math.ceil(bytes / 4) * 4), usage });
}

async function mapRead(device, src, bytes, Kind) {
  const size = Math.max(4, bytes);
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, staging, 0, size);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = staging.getMappedRange().slice(0, size);
  staging.unmap();
  staging.destroy();
  return new Kind(copy);
}

const readF32 = (device, src, count) => mapRead(device, src, count * 4, Float32Array);
const readU32 = (device, src, count) => mapRead(device, src, count * 4, Uint32Array);

// Chrome exposes only a generic adapter description ("GPU"); the WebGL
// renderer string still carries the real card name, which is what a shared
// result should say.
function glRenderer() {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) return '';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const name = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    return typeof name === 'string' ? name : '';
  } catch {
    return '';
  }
}

function stats(values, m) {
  let sum = 0;
  let sumSq = 0;
  for (let i = 0; i < m; i++) {
    sum += values[i];
    sumSq += values[i] * values[i];
  }
  const mean = sum / m;
  return { mean, std: Math.sqrt(Math.max(0, sumSq / m - mean * mean)) };
}

export class Gpu {
  constructor(adapter, device) {
    this.adapter = adapter;
    this.device = device;
    this.pipes = {};
    this.info = adapter.info || {};
  }

  static async create() {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not available in this browser (Chrome/Edge 113+, Safari 26+, Firefox with dom.webgpu.enabled).');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('No adapter: GPU disabled, no driver, or hardware acceleration is off.');
    }
    // Ask for the largest buffers this adapter allows. Browsers expose a
    // conservative default per buffer; the adapter may allow more.
    let device;
    try {
      device = await adapter.requestDevice({
        requiredLimits: {
          maxBufferSize: adapter.limits.maxBufferSize,
          maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        },
      });
    } catch {
      device = await adapter.requestDevice();
    }
    return new Gpu(adapter, device);
  }

  pipe(key, code) {
    let p = this.pipes[key];
    if (p) return p;
    const module = this.device.createShaderModule({ code });
    const pipeline = this.device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    p = { pipeline, bgl: pipeline.getBindGroupLayout(0) };
    this.pipes[key] = p;
    return p;
  }

  async warmup() {
    const T = new Float32Array(2048).map((_, i) => Math.sin(i * 0.01));
    const Q = T.subarray(0, 64);
    await this.dot(T, Q);
    await this.mass(T, Q, { d: true, mean: true, std: true });
    await this.nearest(T, Q);
    await this.batch([{ name: 'warm', data: T }], [32]);
    return true;
  }

  adapterLabel() {
    const i = this.info;
    const name = i.description || i.device || 'GPU';
    if (!name || name === 'GPU' || name.length < 4) {
      const real = glRenderer();
      if (real) return real;
    }
    return [name, i.architecture, i.vendor].filter(Boolean).join(' · ');
  }

  limits() {
    const l = this.device.limits;
    return {
      maxBuffer: l.maxBufferSize,
      maxBinding: l.maxStorageBufferBindingSize,
      workgroupStorage: l.maxComputeWorkgroupStorageSize,
    };
  }

  adapterLimits() {
    const l = this.adapter.limits;
    return { maxBuffer: l.maxBufferSize, maxBinding: l.maxStorageBufferBindingSize };
  }

  // Outputs per pass. Chunking is what makes the buffer cap a number of
  // passes instead of a refusal.
  maxOutPerChunk(m) {
    const bytes = this.device.limits.maxStorageBufferBindingSize;
    return Math.max(1024, Math.floor(bytes / 4) - m - 8);
  }

  // ---- sliding dot product -------------------------------------------------
  async _dotChunk(Ts, n, Q, m, nout) {
    const dev = this.device;
    const { pipeline, bgl } = this.pipe('dot', DOT_WGSL);
    const bT = buf(dev, n * 4);
    const bQ = buf(dev, m * 4);
    const bO = buf(dev, nout * 4);
    const bP = buf(dev, 16, UNIFORM);

    const t0 = performance.now();
    dev.queue.writeBuffer(bT, 0, Ts);
    dev.queue.writeBuffer(bQ, 0, Q);
    dev.queue.writeBuffer(bP, 0, new Uint32Array([n, m, nout, nchunksOf(m)]));
    await dev.queue.onSubmittedWorkDone();
    const t1 = performance.now();

    const enc = dev.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pipeline);
    cp.setBindGroup(0, dev.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: bT } },
        { binding: 1, resource: { buffer: bQ } },
        { binding: 2, resource: { buffer: bO } },
        { binding: 3, resource: { buffer: bP } },
      ],
    }));
    cp.dispatchWorkgroups(Math.ceil(nout / BLOCK));
    cp.end();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
    const t2 = performance.now();

    const out = await readF32(dev, bO, nout);
    const t3 = performance.now();
    [bT, bQ, bO, bP].forEach((b) => b.destroy());
    return { out, stages: { upload: t1 - t0, dispatch: t2 - t1, readback: t3 - t2 } };
  }

  async dot(T, Q) {
    const n = T.length;
    const m = Q.length;
    const nout = n - m + 1;
    if (nout < 1) throw new Error('window longer than series');
    const cap = this.maxOutPerChunk(m);
    if (nout <= cap) {
      const r = await this._dotChunk(T, n, Q, m, nout);
      return { ...r, chunks: 1 };
    }
    const parts = [];
    const stages = { upload: 0, dispatch: 0, readback: 0 };
    for (let start = 0; start < nout; start += cap) {
      const len = Math.min(cap, nout - start);
      const r = await this._dotChunk(T.subarray(start, start + len + m - 1), len + m - 1, Q, m, len);
      parts.push(r.out);
      stages.upload += r.stages.upload;
      stages.dispatch += r.stages.dispatch;
      stages.readback += r.stages.readback;
    }
    const out = new Float32Array(nout);
    let off = 0;
    for (const p of parts) { out.set(p, off); off += p.length; }
    return { out, stages, chunks: parts.length };
  }

  // ---- double-float sliding dot product ------------------------------------
  // Same tiling, but every accumulate is exact to ~48 bits, so the result
  // matches a float64 reference instead of a float32 one.
  async dotDF(T, Q) {
    const n = T.length;
    const m = Q.length;
    const nout = n - m + 1;
    if (nout < 1) throw new Error('window longer than series');
    const dev = this.device;
    const { pipeline, bgl } = this.pipe('dotDF', DOT_DF_WGSL);

    const bT = buf(dev, n * 4);
    const bQ = buf(dev, m * 4);
    const bHi = buf(dev, nout * 4);
    const bLo = buf(dev, nout * 4);
    const bP = buf(dev, 16, UNIFORM);

    const t0 = performance.now();
    dev.queue.writeBuffer(bT, 0, T);
    dev.queue.writeBuffer(bQ, 0, Q);
    dev.queue.writeBuffer(bP, 0, new Uint32Array([n, m, nout, nchunksOf(m)]));
    await dev.queue.onSubmittedWorkDone();
    const t1 = performance.now();

    const enc = dev.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pipeline);
    cp.setBindGroup(0, dev.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: bT } },
        { binding: 1, resource: { buffer: bQ } },
        { binding: 2, resource: { buffer: bHi } },
        { binding: 3, resource: { buffer: bLo } },
        { binding: 4, resource: { buffer: bP } },
      ],
    }));
    cp.dispatchWorkgroups(Math.ceil(nout / BLOCK));
    cp.end();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
    const t2 = performance.now();

    const hi = await readF32(dev, bHi, nout);
    const lo = await readF32(dev, bLo, nout);
    const t3 = performance.now();
    [bT, bQ, bHi, bLo, bP].forEach((b) => b.destroy());
    return { hi, lo, stages: { upload: t1 - t0, dispatch: t2 - t1, readback: t3 - t2 } };
  }

  // ---- distance profile + rolling stats ------------------------------------
  async _massChunk(Ts, n, Q, m, nout, want) {
    const dev = this.device;
    const { pipeline, bgl } = this.pipe('mass', MASS_WGSL);
    const fin = this.pipe('fin', FIN_WGSL);

    const bT = buf(dev, n * 4);
    const bQ = buf(dev, m * 4);
    const bOD = buf(dev, nout * 4);
    const bOS = buf(dev, nout * 4);
    const bOQ = buf(dev, nout * 4);
    const bD = buf(dev, nout * 4);
    const bM = buf(dev, nout * 4);
    const bS = buf(dev, nout * 4);
    const bP = buf(dev, 16, UNIFORM);
    const bF = buf(dev, 32, UNIFORM);

    const q = stats(Q, m);
    const finArr = new ArrayBuffer(32);
    new Float32Array(finArr, 0, 3).set([m, q.mean, q.std]);
    new Uint32Array(finArr, 12, 5).set([q.std < 1e-7 ? 1 : 0, nout, 0, 0, 0]);

    const t0 = performance.now();
    dev.queue.writeBuffer(bT, 0, Ts);
    dev.queue.writeBuffer(bQ, 0, Q);
    dev.queue.writeBuffer(bP, 0, new Uint32Array([n, m, nout, nchunksOf(m)]));
    dev.queue.writeBuffer(bF, 0, finArr);
    await dev.queue.onSubmittedWorkDone();
    const t1 = performance.now();

    const enc = dev.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pipeline);
    cp.setBindGroup(0, dev.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: bT } },
        { binding: 1, resource: { buffer: bQ } },
        { binding: 2, resource: { buffer: bOD } },
        { binding: 3, resource: { buffer: bOS } },
        { binding: 4, resource: { buffer: bOQ } },
        { binding: 5, resource: { buffer: bP } },
      ],
    }));
    cp.dispatchWorkgroups(Math.ceil(nout / BLOCK));
    cp.setPipeline(fin.pipeline);
    cp.setBindGroup(0, dev.createBindGroup({
      layout: fin.bgl,
      entries: [
        { binding: 0, resource: { buffer: bOD } },
        { binding: 1, resource: { buffer: bOS } },
        { binding: 2, resource: { buffer: bOQ } },
        { binding: 3, resource: { buffer: bD } },
        { binding: 4, resource: { buffer: bM } },
        { binding: 5, resource: { buffer: bS } },
        { binding: 6, resource: { buffer: bF } },
      ],
    }));
    cp.dispatchWorkgroups(Math.ceil(nout / 256));
    cp.end();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
    const t2 = performance.now();

    const res = {};
    if (want.d) res.d = await readF32(dev, bD, nout);
    if (want.mean) res.mean = await readF32(dev, bM, nout);
    if (want.std) res.std = await readF32(dev, bS, nout);
    const t3 = performance.now();

    [bT, bQ, bOD, bOS, bOQ, bD, bM, bS, bP, bF].forEach((b) => b.destroy());
    res.stages = { upload: t1 - t0, dispatch: t2 - t1, readback: t3 - t2 };
    return res;
  }

  async mass(T, Q, opts = {}) {
    const n = T.length;
    const m = Q.length;
    const nout = n - m + 1;
    if (nout < 1) throw new Error('window longer than series');
    const want = { d: true, mean: false, std: false, ...opts };
    const cap = this.maxOutPerChunk(m);

    if (nout <= cap) {
      const r = await this._massChunk(T, n, Q, m, nout, want);
      return { ...r, chunks: 1 };
    }
    const keys = Object.keys(want).filter((k) => want[k]);
    const out = Object.fromEntries(keys.map((k) => [k, new Float32Array(nout)]));
    const stages = { upload: 0, dispatch: 0, readback: 0 };
    let chunks = 0;
    for (let start = 0; start < nout; start += cap) {
      const len = Math.min(cap, nout - start);
      const r = await this._massChunk(T.subarray(start, start + len + m - 1), len + m - 1, Q, m, len, want);
      for (const k of keys) out[k].set(r[k], start);
      stages.upload += r.stages.upload;
      stages.dispatch += r.stages.dispatch;
      stages.readback += r.stages.readback;
      chunks++;
    }
    out.stages = stages;
    out.chunks = chunks;
    return out;
  }

  // ---- full matrix profile (STUMP) -----------------------------------------
  // Every window against every other window, trivial matches excluded.
  // Forward pass gives the nearest neighbour to the RIGHT, the pass over the
  // reversed series gives the one to the LEFT; the two are merged into
  // [profile, index, left_index, right_index] — the shape stumpy returns.
  async profile(T, m, opts = {}) {
    const ignoreTrivial = opts.ignoreTrivial !== false;
    const n = T.length;
    const nout = n - m + 1;
    if (nout < 2) throw new Error('window too long for a matrix profile');

    const ones = new Float32Array(m).fill(1);
    const st = await this.mass(T, ones, { d: false, mean: true, std: true });

    const t0 = performance.now();
    const fwd = await this._profileOnce(T, m, st.mean, st.std, ignoreTrivial);

    const revT = new Float32Array(n);
    for (let i = 0; i < n; i++) revT[i] = T[n - 1 - i];
    const revMean = new Float32Array(nout);
    const revStd = new Float32Array(nout);
    for (let i = 0; i < nout; i++) {
      revMean[i] = st.mean[nout - 1 - i];
      revStd[i] = st.std[nout - 1 - i];
    }
    const rev = await this._profileOnce(revT, m, revMean, revStd, ignoreTrivial);
    const total = performance.now() - t0;

    const P = new Float32Array(nout);
    const I = new Int32Array(nout).fill(-1);
    const IL = new Int32Array(nout).fill(-1);
    const IR = new Int32Array(nout).fill(-1);

    for (let i = 0; i < nout; i++) {
      const right = fwd.d2[i];
      const left = rev.d2[nout - 1 - i];
      const rightJ = fwd.idx[i] === 0xffffffff ? -1 : fwd.idx[i];
      const leftJ = rev.idx[nout - 1 - i] === 0xffffffff ? -1 : nout - 1 - rev.idx[nout - 1 - i];

      IR[i] = rightJ;
      IL[i] = leftJ;

      let best = Infinity;
      let bidx = -1;
      if (Number.isFinite(right) && right < best) { best = right; bidx = rightJ; }
      if (Number.isFinite(left) && left < best) { best = left; bidx = leftJ; }
      P[i] = Number.isFinite(best) ? Math.sqrt(best) : NaN;
      I[i] = bidx;
    }

    return {
      profile: P, index: I, leftIndex: IL, rightIndex: IR,
      stages: { upload: st.stages.upload, dispatch: total, readback: st.stages.readback },
      excl: ignoreTrivial ? Math.max(1, Math.floor(m / 4)) : 0,
    };
  }

  async _profileOnce(T, m, mean, std, ignoreTrivial = true) {
    const n = T.length;
    const nout = n - m + 1;
    const dev = this.device;

    // stumpy: trivial when |i - j| <= floor(m/4); ignore_trivial=False keeps all
    const excl = ignoreTrivial ? Math.max(1, Math.floor(m / 4)) : 0;
    const dStart = excl + 1;
    const dCount = Math.max(1, nout - dStart);
    const nWG = Math.ceil(dCount / 256);
    const partBytes = nout * nWG * 4;
    const limit = dev.limits.maxStorageBufferBindingSize;
    if (partBytes > limit) {
      throw new Error(`matrix profile needs ${(partBytes / 1048576).toFixed(0)} MB of scratch, limit is ${(limit / 1048576).toFixed(0)} MB — use a shorter series or a larger window`);
    }

    const { pipeline, bgl } = this.pipe('stump', STUMP_WGSL);
    const red = this.pipe('stumpReduce', STUMP_REDUCE_WGSL);

    const bT = buf(dev, n * 4);
    const bMean = buf(dev, nout * 4);
    const bStd = buf(dev, nout * 4);
    const bPart = buf(dev, partBytes);
    const bPartI = buf(dev, partBytes);
    const bProf = buf(dev, nout * 4);
    const bIdx = buf(dev, nout * 4);
    const bP = buf(dev, 32, UNIFORM);
    const bR = buf(dev, 16, UNIFORM);

    dev.queue.writeBuffer(bT, 0, T);
    dev.queue.writeBuffer(bMean, 0, mean);
    dev.queue.writeBuffer(bStd, 0, std);
    dev.queue.writeBuffer(bP, 0, new Uint32Array([n, m, nout, dStart, nWG, excl, 0, 0]));
    dev.queue.writeBuffer(bR, 0, new Uint32Array([nout, nWG, 0, 0]));

    const enc = dev.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pipeline);
    cp.setBindGroup(0, dev.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: bT } },
        { binding: 1, resource: { buffer: bMean } },
        { binding: 2, resource: { buffer: bStd } },
        { binding: 3, resource: { buffer: bPart } },
        { binding: 4, resource: { buffer: bPartI } },
        { binding: 5, resource: { buffer: bP } },
      ],
    }));
    cp.dispatchWorkgroups(nWG);
    cp.setPipeline(red.pipeline);
    cp.setBindGroup(0, dev.createBindGroup({
      layout: red.bgl,
      entries: [
        { binding: 0, resource: { buffer: bPart } },
        { binding: 1, resource: { buffer: bPartI } },
        { binding: 2, resource: { buffer: bProf } },
        { binding: 3, resource: { buffer: bIdx } },
        { binding: 4, resource: { buffer: bR } },
      ],
    }));
    cp.dispatchWorkgroups(Math.ceil(nout / 256));
    cp.end();
    dev.queue.submit([enc.finish()]);

    const raw = await readF32(dev, bProf, nout);
    const rawIdx = await readU32(dev, bIdx, nout);
    const d2 = new Float32Array(nout);
    for (let i = 0; i < nout; i++) d2[i] = raw[i] < 1e30 ? raw[i] * raw[i] : NaN;
    [bT, bMean, bStd, bPart, bPartI, bProf, bIdx, bP, bR].forEach((b) => b.destroy());
    return { d2, idx: rawIdx };
  }

  // ---- nearest neighbour: argmin over the distance profile -----------------
  async nearest(T, Q) {
    const { d, stages, chunks } = await this.mass(T, Q, { d: true });
    const nout = d.length;
    const dev = this.device;
    const { pipeline, bgl } = this.pipe('argmin', ARGMIN_WGSL);
    const groups = Math.ceil(nout / 256);

    const bD = buf(dev, nout * 4);
    const bV = buf(dev, groups * 4);
    const bI = buf(dev, groups * 4);
    const bP = buf(dev, 16, UNIFORM);
    dev.queue.writeBuffer(bD, 0, d);
    dev.queue.writeBuffer(bP, 0, new Uint32Array([nout, 0, 0, 0]));

    const enc = dev.createCommandEncoder();
    const cp = enc.beginComputePass();
    cp.setPipeline(pipeline);
    cp.setBindGroup(0, dev.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: bD } },
        { binding: 1, resource: { buffer: bV } },
        { binding: 2, resource: { buffer: bI } },
        { binding: 3, resource: { buffer: bP } },
      ],
    }));
    cp.dispatchWorkgroups(groups);
    cp.end();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();

    const vals = await readF32(dev, bV, groups);
    const idxs = await readU32(dev, bI, groups);
    let best = Infinity;
    let bestIdx = -1;
    for (let i = 0; i < groups; i++) {
      if (vals[i] < best) { best = vals[i]; bestIdx = idxs[i]; }
    }
    [bD, bV, bI, bP].forEach((b) => b.destroy());
    return { index: bestIdx, distance: best, profile: d, stages, chunks };
  }

  // ---- batch: many series, many window sizes -------------------------------
  // Data stays resident for the whole run: one upload, one readback.
  async batch(series, windows) {
    const dev = this.device;
    const { pipeline, bgl } = this.pipe('mass', MASS_WGSL);
    const fin = this.pipe('fin', FIN_WGSL);

    const tasks = [];
    for (let s = 0; s < series.length; s++) {
      for (const m of windows) {
        if (m >= 1 && m <= series[s].data.length) tasks.push({ s, m });
      }
    }
    if (!tasks.length) throw new Error('no valid (series, window) task');

    const t0 = performance.now();
    const handles = series.map((s) => {
      const n = s.data.length;
      const valid = windows.filter((m) => m >= 1 && m <= n);
      const noutMax = n - Math.min(...valid) + 1;
      const h = {
        n,
        T: buf(dev, n * 4),
        D: buf(dev, noutMax * 4),
        M: buf(dev, noutMax * 4),
        S: buf(dev, noutMax * 4),
        OD: buf(dev, noutMax * 4),
        OS: buf(dev, noutMax * 4),
        OQ: buf(dev, noutMax * 4),
        Q: {},
        bP: buf(dev, 16, UNIFORM),
        bF: buf(dev, 32, UNIFORM),
      };
      dev.queue.writeBuffer(h.T, 0, s.data);
      for (const m of valid) {
        h.Q[m] = buf(dev, m * 4);
        dev.queue.writeBuffer(h.Q[m], 0, s.data.subarray(0, m));
      }
      return h;
    });
    await dev.queue.onSubmittedWorkDone();
    const upload = performance.now() - t0;

    const t1 = performance.now();
    const meta = [];
    for (const task of tasks) {
      const h = handles[task.s];
      const m = task.m;
      const nout = h.n - m + 1;
      const qs = stats(series[task.s].data, m);
      const finArr = new ArrayBuffer(32);
      new Float32Array(finArr, 0, 3).set([m, qs.mean, qs.std]);
      new Uint32Array(finArr, 12, 5).set([qs.std < 1e-7 ? 1 : 0, nout, 0, 0, 0]);

      dev.queue.writeBuffer(h.bP, 0, new Uint32Array([h.n, m, nout, nchunksOf(m)]));
      dev.queue.writeBuffer(h.bF, 0, finArr);

      const enc = dev.createCommandEncoder();
      const cp = enc.beginComputePass();
      cp.setPipeline(pipeline);
      cp.setBindGroup(0, dev.createBindGroup({
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: h.T } },
          { binding: 1, resource: { buffer: h.Q[m] } },
          { binding: 2, resource: { buffer: h.OD } },
          { binding: 3, resource: { buffer: h.OS } },
          { binding: 4, resource: { buffer: h.OQ } },
          { binding: 5, resource: { buffer: h.bP } },
        ],
      }));
      cp.dispatchWorkgroups(Math.ceil(nout / BLOCK));
      cp.setPipeline(fin.pipeline);
      cp.setBindGroup(0, dev.createBindGroup({
        layout: fin.bgl,
        entries: [
          { binding: 0, resource: { buffer: h.OD } },
          { binding: 1, resource: { buffer: h.OS } },
          { binding: 2, resource: { buffer: h.OQ } },
          { binding: 3, resource: { buffer: h.D } },
          { binding: 4, resource: { buffer: h.M } },
          { binding: 5, resource: { buffer: h.S } },
          { binding: 6, resource: { buffer: h.bF } },
        ],
      }));
      cp.dispatchWorkgroups(Math.ceil(nout / 256));
      cp.end();
      dev.queue.submit([enc.finish()]);
      meta.push({ ...task, nout });
    }
    await dev.queue.onSubmittedWorkDone();
    const dispatch = performance.now() - t1;

    // one staging buffer and one map for the whole batch
    const t2 = performance.now();
    const sizes = meta.map((r) => r.nout * 4);
    const totalBytes = Math.max(4, sizes.reduce((a, b) => a + b, 0));
    const staging = dev.createBuffer({ size: totalBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    let off = 0;
    const enc2 = dev.createCommandEncoder();
    for (let i = 0; i < meta.length; i++) {
      enc2.copyBufferToBuffer(handles[meta[i].s].D, 0, staging, off, sizes[i]);
      off += sizes[i];
    }
    dev.queue.submit([enc2.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const view = new Uint8Array(staging.getMappedRange());
    const profiles = [];
    let p = 0;
    for (let i = 0; i < meta.length; i++) {
      const copy = view.slice(p, p + sizes[i]);
      profiles.push({ ...meta[i], d: new Float32Array(copy.buffer, copy.byteOffset, meta[i].nout) });
      p += sizes[i];
    }
    staging.unmap();
    staging.destroy();
    const readback = performance.now() - t2;

    handles.forEach((h) => {
      [h.T, h.D, h.M, h.S, h.OD, h.OS, h.OQ, h.bP, h.bF].forEach((b) => b.destroy());
      Object.values(h.Q).forEach((b) => b.destroy());
    });

    return { profiles, stages: { upload, dispatch, readback }, tasks: meta.length };
  }
}
