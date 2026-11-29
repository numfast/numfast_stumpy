import { Gpu } from './lib/gpu.js';
import { dot as cpuDot, distanceProfile as cpuMass, argmin as cpuArgmin, matrixProfile as cpuProfile, maxAbsDiff, maxAbs } from './lib/reference.js';
import { ecgLike, randomWalk, sensorBatch } from './lib/synth.js';
import { parseFile } from './lib/parsers.js';
import { initI18n, setLang, getLang, t, apply } from './lib/i18n.js';
import { Chart } from './lib/chart.js';
import { runChecks, runPrecision } from './lib/tests.js';
import { topMatches, profileStats, repeatShare, lowest } from './lib/analysis.js';

const $ = (id) => document.getElementById(id);
const GALLERY_KEY = 'numfast_demo_gallery_v1';

const chart = new Chart(document.getElementById('plot'));

const state = {
  gpu: null,
  series: [],
  ready: false,
  single: null,
  batch: null,
  last: null,
};

let markReady;
const readyPromise = new Promise((r) => { markReady = r; });

// ---------- formatting -------------------------------------------------------
const ms = (v) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
const num = (v) => v.toLocaleString(getLang() === 'ru' ? 'ru-RU' : 'en-US');
const pct = (v) => (v * 100).toFixed(2) + '%';

function browserOs() {
  const ua = navigator.userAgent;
  const browser =
    /Edg\//.test(ua) ? 'Edge' :
    /OPR\//.test(ua) ? 'Opera' :
    /Chrome\//.test(ua) ? 'Chrome' :
    /Firefox\//.test(ua) ? 'Firefox' :
    /Safari\//.test(ua) ? 'Safari' : 'browser';
  const os =
    /Android/.test(ua) ? 'Android' :
    /iPhone|iPad|iPod/.test(ua) ? 'iOS' :
    /Windows/.test(ua) ? 'Windows' :
    /Mac OS X/.test(ua) ? 'macOS' :
    /Linux/.test(ua) ? 'Linux' : 'OS';
  return `${browser} · ${os}`;
}

const deviceLabel = () => (state.gpu ? state.gpu.adapterLabel() : '—');

// ---------- GPU --------------------------------------------------------------
async function initGpu() {
  try {
    state.gpu = await Gpu.create();
    $('device-info').innerHTML =
      `<div><span class="k">${t('device.adapter')}</span><b>${deviceLabel()}</b></div>` +
      `<div><span class="k">${t('device.warming')}</span><b>${t('device.compiling')}</b></div>`;
    await state.gpu.warmup();
    state.ready = true;
    renderDevice();
  } catch (e) {
    $('device-info').innerHTML =
      `<div><span class="k">WebGPU</span><b>${t('device.unsupported')}</b></div>`;
    $('device-note').textContent = e.message;
  } finally {
    markReady();
  }
}

function renderDevice() {
  if (!state.gpu) return;
  const l = state.gpu.limits();
  const a = state.gpu.adapterLimits();
  const mb = (v) => `${(v / 1048576).toFixed(0)} MB`;
  const wasmOk = (() => {
    try { return typeof WebAssembly === 'object' && WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0])); }
    catch { return false; }
  })();
  const platform = navigator.userAgentData?.platform || navigator.platform || '—';
  const mem = navigator.deviceMemory ? `${navigator.deviceMemory} GB (оценка)` : '—';

  $('device-info').innerHTML = [
    [t('device.adapter'), deviceLabel()],
    [t('device.browser'), browserOs()],
    [t('device.platform'), platform],
    [t('device.cpu'), `${navigator.hardwareConcurrency || '—'} ${t('device.threads')}`],
    [t('device.ram'), mem],
    [t('device.wasm'), wasmOk ? 'WebAssembly ✓' : '—'],
    [t('device.maxBuffer'), mb(l.maxBuffer)],
    [t('device.maxBinding'), mb(l.maxBinding)],
    [t('device.shared'), `${(l.workgroupStorage / 1024).toFixed(0)} KB`],
  ].map(([k, v]) => `<div><span class="k">${k}</span><b>${v}</b></div>`).join('') +
    (a && (a.maxBuffer > l.maxBuffer || a.maxBinding > l.maxBinding)
      ? `<div><span class="k">${t('device.adapterBinding')}</span><b>${mb(a.maxBinding)}</b></div>`
      : '');
  $('device-note').textContent = t('device.note');
}

// ---------- data -------------------------------------------------------------
function normalize(list) {
  const out = [];
  for (const s of list) {
    const raw = s?.values ?? s?.data;
    if (!raw || raw.length < 8) continue;
    const data = raw instanceof Float32Array ? raw : Float32Array.from(raw);
    if (!Number.isFinite(data[0])) continue;
    out.push({ name: s.name || `series-${out.length + 1}`, data });
  }
  return out;
}

function addSeries(list) {
  const incoming = normalize(list);
  const skipped = [];
  let added = 0;
  for (const s of incoming) {
    const dup = state.series.some((e) => e.name === s.name && e.data.length === s.data.length);
    if (dup) { skipped.push(s.name); continue; }
    state.series.push(s);
    added++;
  }
  renderSeries();
  if (skipped.length) $('data-note').textContent = t('data.duplicate', { name: skipped.join(', ') });
  return added;
}

function renderSeries() {
  $('series-list').innerHTML = state.series
    .map((s, i) => `<span class="chip">${s.name} <em>${num(s.data.length)}</em><button data-del="${i}" title="×">×</button></span>`)
    .join('');
  $('series-select').innerHTML = state.series
    .map((s, i) => `<option value="${i}">${s.name} · ${num(s.data.length)}</option>`).join('');
  if (state.series.length && !$('data-note').textContent.includes(':')) {
    $('data-note').textContent = t('data.loaded', { n: state.series.length });
  } else if (state.series.length) {
    $('data-note').textContent = t('data.loaded', { n: state.series.length });
  }
}

$('series-list').addEventListener('click', (e) => {
  const i = e.target.dataset?.del;
  if (i === undefined) return;
  state.series.splice(Number(i), 1);
  renderSeries();
});

$('clear-data').addEventListener('click', () => {
  state.series = [];
  renderSeries();
  $('data-note').textContent = t('data.cleared');
});

document.querySelectorAll('[data-gen]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const kind = btn.dataset.gen;
    if (kind === 'ecg') addSeries([{ name: 'ECG-like', values: ecgLike(1 << 18) }]);
    if (kind === 'walk') addSeries([{ name: 'RandomWalk', values: randomWalk(1 << 20) }]);
    if (kind === 'batch') addSeries(sensorBatch(50, 20000).map((s) => ({ name: s.name, values: s.data })));
  });
});

$('file-input').addEventListener('change', async (e) => {
  const files = Array.from(e.target.files || []);
  for (const f of files) {
    try {
      const isText = /\.(csv|txt|tsv)$/i.test(f.name);
      const payload = isText ? await f.text() : await f.arrayBuffer();
      addSeries(parseFile(f.name, payload));
    } catch (err) {
      $('data-note').textContent = t('err.read', { name: f.name, msg: err.message });
    }
  }
  e.target.value = '';
});

// ---------- result panel -----------------------------------------------------
const DIST_THRESHOLD = 1.0;

function analyse(task, values, m, extra = {}) {
  if (task === 'stump') {
    const finite = Array.from(values).filter(Number.isFinite);
    const st = profileStats(values);
    const idx = extra.index || null;
    const motifs = lowest(values, 3, Math.max(1, Math.floor(m / 2)))
      .map((p) => ({ ...p, neighbor: idx ? idx[p.i] : -1 }));
    const anomaly = { pos: st.maxIdx, dist: st.max, neighbor: idx ? idx[st.maxIdx] : -1 };
    return {
      kind: 'matrix',
      stats: st,
      motifs,
      anomaly,
      share: repeatShare(values, DIST_THRESHOLD),
      finite: finite.length,
    };
  }
  if (task === 'dot') {
    let pos = 0;
    let best = -Infinity;
    for (let i = 0; i < values.length; i++) if (values[i] > best) { best = values[i]; pos = i; }
    return { kind: 'dot', pos, value: best };
  }
  if (task === 'stats') {
    const st = profileStats(values);
    return { kind: 'stats', min: st.min, minIdx: st.minIdx, max: st.max, maxIdx: st.maxIdx };
  }
  const st = profileStats(values);
  const matches = topMatches(values, { m, topK: 5, skipAround: 0 });
  return {
    kind: 'profile',
    stats: st,
    matches,
    share: repeatShare(values, DIST_THRESHOLD),
    nnIndex: extra.nnIndex ?? matches[0]?.i ?? null,
    nnDist: extra.nnDist ?? matches[0]?.v ?? null,
  };
}

function fmtIdx(v) { return num(Math.round(v)); }

// Every position in the panel is a link: clicking centres the chart on it.
function jump(pos) {
  return `<a href="#" class="jump" data-focus="${Math.round(pos)}">${fmtIdx(pos)}</a>`;
}

$('result-panel').addEventListener('click', (e) => {
  const a = e.target.closest('.jump');
  if (!a) return;
  e.preventDefault();
  const pos = Number(a.dataset.focus);
  const m = state.single?.m || 100;
  chart.focus(pos, pos + m);
});

function renderResults() {
  const r = state.single;
  const box = $('result-panel');
  if (!r || !r.analysis) { box.innerHTML = ''; return; }
  const a = r.analysis;
  const m = r.m;
  const parts = [];

  if (a.kind === 'dot') {
    parts.push(`<h4>${t('res.title')}</h4>
      <div class="verdict">${t('res.head.dot', { pos: jump(a.pos) })}</div>`);
  } else if (a.kind === 'stats') {
    parts.push(`<h4>${t('res.title')}</h4>
      <div class="verdict">${t('res.head.stats', {
        min: a.min.toFixed(3), pmin: jump(a.minIdx),
        max: a.max.toFixed(3), pmax: jump(a.maxIdx),
      })}</div>`);
  } else if (a.kind === 'matrix') {
    const top = a.motifs[0];
    parts.push(`<h4>${t('res.title')} — ${t('res.head.matrix')}</h4>`);
    parts.push(`<div class="verdict">` +
      (top ? `${t('res.motif', {
        pos: jump(top.i),
        dist: top.v.toFixed(3),
        neighbor: top.neighbor >= 0 ? jump(top.neighbor) : '—',
      })}<br>` : '') +
      `${t('res.unique', { pos: jump(a.stats.maxIdx), dist: a.stats.max.toFixed(3) })}<br>` +
      `${t('res.share', { t: DIST_THRESHOLD.toFixed(1), pct: pct(a.share) })}</div>`);
    if (a.motifs.length) {
      parts.push(`<h4>${t('res.motifs')}</h4><table class="tbl"><thead><tr>` +
        `<th>${t('res.th.pos')}</th><th>${t('res.th.neighbor')}</th><th>${t('res.th.dist')}</th></tr></thead><tbody>` +
        a.motifs.map((p) => `<tr><td class="hit">${jump(p.i)}</td>` +
          `<td>${p.neighbor >= 0 ? jump(p.neighbor) : '—'}</td>` +
          `<td>${p.v.toFixed(4)}</td></tr>`).join('') +
        `</tbody></table>`);
    }
  } else {
    parts.push(`<h4>${t('res.title')} — ${t('res.head.mass')}</h4>`);
    parts.push(`<div class="verdict">${t('res.template', { a: 0, b: m - 1, m })} · ` +
      `${t('res.repeats', { n: a.matches.length })}<br>` +
      `${t('res.anomaly', { pos: jump(a.stats.maxIdx), dist: a.stats.max.toFixed(3) })}<br>` +
      `${t('res.share', { t: DIST_THRESHOLD.toFixed(1), pct: pct(a.share) })}</div>`);
    if (a.matches.length) {
      parts.push(`<table class="tbl"><thead><tr><th>${t('res.th.pos')}</th><th>${t('res.th.dist')}</th></tr></thead><tbody>` +
        a.matches.map((p) => `<tr><td class="hit">${jump(p.i)}</td><td>${p.v.toFixed(4)}</td></tr>`).join('') +
        `</tbody></table>`);
    } else {
      parts.push(`<p class="note">${t('res.none')}</p>`);
    }
  }

  box.innerHTML = parts.join('');
  renderMarkers(r, a);
}

function renderMarkers(r, a) {
  const m = r.m;
  if (a.kind === 'matrix') {
    const marks = a.motifs.map((p) => ({ start: p.i, end: p.i + m, color: 'rgba(110,231,183,0.20)', dot: '#6ee7b7' }));
    marks.push({ start: a.stats.maxIdx, end: a.stats.maxIdx + m, color: 'rgba(251,191,36,0.18)', dot: '#fbbf24' });
    chart.setMarkers(marks);
    return;
  }
  if (a.kind === 'profile') {
    const marks = [{ start: 0, end: m, color: 'rgba(110,231,183,0.20)', dot: '#6ee7b7' }];
    for (const p of a.matches) marks.push({ start: p.i, end: p.i + m, color: 'rgba(78,161,255,0.20)', dot: '#4ea1ff' });
    marks.push({ start: a.stats.maxIdx, end: a.stats.maxIdx + m, color: 'rgba(251,191,36,0.18)', dot: '#fbbf24' });
    chart.setMarkers(marks);
  } else if (a.kind === 'stats' || a.kind === 'dot') {
    const pos = a.kind === 'dot' ? a.pos : a.maxIdx;
    chart.setMarkers([{ start: pos, end: pos + m, color: 'rgba(110,231,183,0.20)', dot: '#6ee7b7' }]);
  } else {
    chart.setMarkers([]);
  }
}

// ---------- single task ------------------------------------------------------
function renderSingle() {
  const r = state.single;
  if (!r) return;
  $('r-gpu').textContent = ms(r.gpuMs);
  $('r-cpu').textContent = ms(r.cpuMs);
  $('r-speed').textContent = `${r.speed.toFixed(1)}×`;
  $('r-err').textContent = pct(r.err);

  const parts = [t('single.stages', {
    up: ms(r.stages.upload), disp: ms(r.stages.dispatch), rb: ms(r.stages.readback),
  })];
  if (r.capped) parts.push(t('single.refCapped', { n: num(r.capped.n), total: num(r.capped.total) }));
  if (r.chunks > 1) parts.push(t('single.chunks', { n: r.chunks }));
  $('stage-breakdown').textContent = parts.join(' · ');

  const label = r.task === 'nn'
    ? t('task.nnDetail', { idx: num(r.nnIndex), dist: r.nnDist.toFixed(4) })
    : t(`task.${r.task}`);
  $('single-status').textContent = `${label} · n=${num(r.n)} · m=${r.m} · ${num(r.out)}`;
  chart.setData(r.plot, label);
  renderResults();
}

async function runSingle(task) {
  await readyPromise;
  if (!state.ready) {
    $('single-status').textContent = t('single.noGpu', { msg: $('device-note').textContent || '' });
    return;
  }
  const s = state.series[Number($('series-select').value || 0)];
  if (!s) { $('single-status').textContent = t('single.needData'); return; }

  const m = Math.max(2, Math.min(Number($('window-input').value) || 100, 8192));
  if (m >= s.data.length) { $('single-status').textContent = t('single.windowTooBig'); return; }

  // The matrix profile is O(n^2): keep the demo responsive by using the head
  // of a long series, and say so instead of silently changing the data.
  const truncated = task === 'stump' && s.data.length > 30000;
  const data = truncated ? s.data.subarray(0, 30000) : s.data;
  const Q = data.subarray(0, m);
  $('single-status').textContent = truncated
    ? `${t('single.computing')} ${t('single.truncated', { n: num(30000) })}`
    : t('single.computing');
  await new Promise((r) => setTimeout(r, 10));

  try {
    const capOut = Math.max(500, Math.min(data.length - m + 1, Math.floor(2e7 / Math.max(1, m))));
    const capLen = capOut + m - 1;

    const t0 = performance.now();
    let gpuOut;
    let stages;
    let chunks = 1;
    let nnIndex = null;
    let nnDist = null;

    if (task === 'dot') {
      const r = await state.gpu.dot(data, Q);
      gpuOut = r.out; stages = r.stages; chunks = r.chunks;
    } else if (task === 'mass') {
      const r = await state.gpu.mass(data, Q, { d: true });
      gpuOut = r.d; stages = r.stages; chunks = r.chunks;
    } else if (task === 'stats') {
      const r = await state.gpu.mass(data, Q, { d: false, mean: true, std: true });
      gpuOut = r.mean; stages = r.stages; chunks = r.chunks;
    } else if (task === 'stump') {
      const r = await state.gpu.profile(data, m);
      gpuOut = r.profile; stages = r.stages; chunks = 1;
      nnIndex = r.index;
    } else {
      const r = await state.gpu.nearest(data, Q);
      gpuOut = r.profile; stages = r.stages; chunks = r.chunks;
      nnIndex = r.index; nnDist = r.distance;
    }
    const gpuMs = performance.now() - t0;

    const c0 = performance.now();
    let refArr = null;
    if (task === 'dot') refArr = cpuDot(data.subarray(0, capLen), Q);
    else if (task === 'stats') refArr = cpuMass(data.subarray(0, capLen), Q).mean;
    else if (task === 'stump') {
      // O(n^2 m) on the CPU: keep it to short series, otherwise skip the check
      if (data.length <= 2500) refArr = cpuProfile(data, m);
    } else {
      refArr = cpuMass(data.subarray(0, capLen), Q).d;
      if (task === 'nn') cpuArgmin(refArr);
    }
    const cpuMs = performance.now() - c0;

    let err = 0;
    let speed = 0;
    if (refArr && refArr.length) {
      let worst = 0;
      for (let i = 0; i < refArr.length; i++) {
        if (!Number.isFinite(refArr[i]) || !Number.isFinite(gpuOut[i])) continue;
        const d = Math.abs(gpuOut[i] - refArr[i]);
        if (d > worst) worst = d;
      }
      err = worst / Math.max(1e-9, maxAbs(Array.from(refArr).filter(Number.isFinite)));
      speed = (cpuMs / refArr.length) / (gpuMs / gpuOut.length);
    }

    state.single = {
      task, index: task === 'stump' ? nnIndex : null,
      n: data.length, m, out: gpuOut.length, gpuMs, cpuMs, speed, err,
      stages, chunks, nnIndex, nnDist, plot: gpuOut,
      capped: refArr && refArr.length < gpuOut.length
        ? { n: refArr.length, total: gpuOut.length }
        : null,
      analysis: analyse(task, gpuOut, m, { nnIndex, nnDist, index: task === 'stump' ? nnIndex : null }),
    };
    renderSingle();

    const label = task === 'nn'
      ? `${t('task.nn')} #${nnIndex} d=${nnDist.toFixed(4)}`
      : t(`task.${task}`);
    state.last = {
      ts: new Date().toISOString(),
      device: deviceLabel(),
      env: browserOs(),
      task: label,
      n: data.length,
      m,
      gpuMs,
      cpuMs,
      speedup: speed,
      err,
      lang: getLang(),
    };
    pushGallery(state.last);
  } catch (e) {
    $('single-status').textContent = t('single.error', { msg: e.message });
  }
}

document.querySelectorAll('[data-task]').forEach((b) => {
  b.addEventListener('click', () => runSingle(b.dataset.task));
});

// ---------- batch ------------------------------------------------------------
function parseWindows(text) {
  return text.split(/[,;\s]+/).map(Number).filter((v) => Number.isFinite(v) && v >= 2).slice(0, 12);
}

function renderBatch() {
  const b = state.batch;
  if (!b) return;
  $('b-tasks').textContent = num(b.tasks);
  $('b-batch').textContent = ms(b.total);
  $('b-single').textContent = b.oneByOne ? ms(b.oneByOne) : '—';
  $('b-gain').textContent = b.oneByOne ? `${(b.oneByOne / b.total).toFixed(1)}×` : '—';
  $('batch-detail').textContent = t('batch.detail', {
    up: ms(b.stages.upload), disp: ms(b.stages.dispatch), rb: ms(b.stages.readback),
    rate: num(Math.round(b.tasks / (b.total / 1000))),
  });
  $('batch-status').textContent = b.oneByOne ? t('batch.explain') : '';

  const box = $('batch-result');
  if (!b.rows) { box.innerHTML = ''; return; }
  const found = b.rows.filter((r) => r.pos !== null && r.dist <= DIST_THRESHOLD);
  const head = `<h4>${t('res.batch.title')}</h4>`;
  if (!b.rows.length) { box.innerHTML = head; return; }

  const best = b.rows[0];
  const verdict = best && best.pos !== null
    ? `<div class="verdict">${t('res.batch.found', {
        n: found.length, total: b.rows.length,
        name: best.name, pos: num(best.pos), dist: best.dist.toFixed(3),
      })}</div>`
    : `<div class="verdict">${t('res.batch.empty')}</div>`;

  const table = `<table class="tbl"><thead><tr>
      <th>${t('res.batch.th.series')}</th><th>m</th>
      <th>${t('res.batch.th.pos')}</th><th>${t('res.batch.th.dist')}</th>
    </tr></thead><tbody>` +
    b.rows.slice(0, 12).map((r) => `<tr>
      <td>${r.name}</td><td>${r.m}</td>
      <td class="${r.dist !== null && r.dist <= DIST_THRESHOLD ? 'hit' : ''}">${r.pos === null ? '—' : num(r.pos)}</td>
      <td>${r.dist === null ? '—' : r.dist.toFixed(4)}</td>
    </tr>`).join('') + '</tbody></table>';

  box.innerHTML = head + verdict + table;
}

async function runBatch() {
  await readyPromise;
  if (!state.ready) { $('batch-status').textContent = t('batch.noGpu'); return; }
  const count = Math.max(1, Math.min(Number($('batch-count').value) || 10, 200));
  const len = Math.max(1000, Math.min(Number($('batch-len').value) || 20000, 1000000));
  const windows = parseWindows($('batch-windows').value);
  if (!windows.length) { $('batch-status').textContent = t('batch.badWindows'); return; }

  const series = sensorBatch(count, len);
  $('batch-status').textContent = t('batch.computing', { tasks: num(count * windows.length) });
  await new Promise((r) => setTimeout(r, 10));

  try {
    const r = await state.gpu.batch(series, windows);
    const total = r.stages.upload + r.stages.dispatch + r.stages.readback;

    // turn every profile into an answer: where does that series repeat itself
    const rows = [];
    for (const p of r.profiles) {
      const best = topMatches(p.d, { m: p.m, topK: 1, skipAround: 0 })[0];
      rows.push({ name: series[p.s]?.name || `#${p.s}`, m: p.m, pos: best ? best.i : null, dist: best ? best.v : null });
    }
    rows.sort((a, b) => (a.dist ?? 1e9) - (b.dist ?? 1e9));

    state.batch = {
      tasks: r.tasks, total, stages: r.stages, oneByOne: null,
      count, len, windows: windows.slice(), rows,
    };
    renderBatch();
    pushGallery({
      ts: new Date().toISOString(), device: deviceLabel(), env: browserOs(),
      task: `batch ${count}×${windows.length}`, n: len * count, m: windows[0],
      gpuMs: total, cpuMs: 0, speedup: 0, err: 0, lang: getLang(),
    });
  } catch (e) {
    $('batch-status').textContent = t('single.error', { msg: e.message });
  }
}

async function runBatchOneByOne() {
  await readyPromise;
  if (!state.ready) return;
  const count = Math.max(1, Math.min(Number($('batch-count').value) || 10, 200));
  const len = Math.max(1000, Math.min(Number($('batch-len').value) || 20000, 1000000));
  const windows = parseWindows($('batch-windows').value);
  const series = sensorBatch(count, len);
  $('batch-status').textContent = t('batch.oneComputing', { tasks: num(count * windows.length) });
  await new Promise((r) => setTimeout(r, 10));

  const t0 = performance.now();
  for (const s of series) {
    for (const m of windows) {
      if (m >= len) continue;
      await state.gpu.mass(s.data, s.data.subarray(0, m), { d: true });
    }
  }
  const total = performance.now() - t0;

  if (!state.batch) {
    state.batch = { tasks: count * windows.length, total: 0, stages: { upload: 0, dispatch: 0, readback: 0 }, oneByOne: total };
  } else {
    state.batch.oneByOne = total;
  }
  renderBatch();
  if (!state.batch.total) $('batch-status').textContent = t('batch.needBatch');
}

$('run-batch').addEventListener('click', runBatch);
$('run-batch-one').addEventListener('click', runBatchOneByOne);

// ---------- gallery ----------------------------------------------------------
const loadGallery = () => {
  try { return JSON.parse(localStorage.getItem(GALLERY_KEY) || '[]'); } catch { return []; }
};
const saveGallery = (rows) => localStorage.setItem(GALLERY_KEY, JSON.stringify(rows.slice(-200)));

function pushGallery(row) {
  const rows = loadGallery();
  rows.push(row);
  saveGallery(rows);
  renderGallery();
}

function renderGallery() {
  const rows = loadGallery().slice().reverse();
  if (!rows.length) {
    $('gallery').innerHTML = `<p class="note">${t('gallery.empty')}</p>`;
    return;
  }
  const head = ['gallery.when', 'gallery.device', 'gallery.env', 'gallery.task',
    'gallery.gpu', 'gallery.cpu', 'gallery.speed', 'gallery.err']
    .map((k) => `<th>${t(k)}</th>`).join('');
  const body = rows.map((r) => `<tr>
    <td>${new Date(r.ts).toLocaleString(getLang() === 'ru' ? 'ru-RU' : 'en-US')}</td>
    <td>${r.device}</td><td>${r.env}</td><td>${r.task}</td>
    <td>${r.gpuMs ? ms(r.gpuMs) : '—'}</td>
    <td>${r.cpuMs ? ms(r.cpuMs) : '—'}</td>
    <td>${r.speedup ? r.speedup.toFixed(1) + '×' : '—'}</td>
    <td>${r.err ? pct(r.err) : '—'}</td>
  </tr>`).join('');
  $('gallery').innerHTML = `<table class="tbl"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

$('share-last').addEventListener('click', async () => {
  if (!state.last) { $('single-status').textContent = t('gallery.needRun'); return; }
  const r = state.last;
  const text = [
    'NumFast WebGPU', r.device, r.env,
    `${r.task} · n=${num(r.n)} · m=${r.m}`,
    `GPU ${ms(r.gpuMs)} ms · CPU(JS) ${ms(r.cpuMs)} ms · ${r.speedup.toFixed(1)}× · err ${pct(r.err)}`,
  ].join(' | ');
  try {
    await navigator.clipboard.writeText(text);
    $('single-status').textContent = t('single.shareDone');
  } catch {
    $('single-status').textContent = text;
  }
});

$('export-gallery').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify(loadGallery(), null, 1)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'numfast-gallery.json';
  a.click();
  URL.revokeObjectURL(a.href);
});

$('import-gallery').addEventListener('change', async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  try {
    const rows = JSON.parse(await f.text());
    if (!Array.isArray(rows)) throw new Error('array expected');
    saveGallery(loadGallery().concat(rows));
    renderGallery();
  } catch (err) {
    $('single-status').textContent = t('gallery.importFail', { msg: err.message });
  }
  e.target.value = '';
});

$('clear-gallery').addEventListener('click', () => {
  localStorage.removeItem(GALLERY_KEY);
  renderGallery();
});

// ---------- device checks ----------------------------------------------------
let checksRan = null;

function renderChecks(rows, elapsedMs) {
  const box = $('checks-result');
  if (!rows) { box.innerHTML = ''; return; }
  const passed = rows.filter((r) => r.pass).length;
  const head = `<div class="verdict">${t(passed === rows.length ? 'checks.passed' : 'checks.failed', {
    n: passed, total: rows.length, ms: elapsedMs.toFixed(0),
  })}</div>`;
  const msCell = (v) => (v === null || v === undefined ? '—' : ms(v));
  const table = `<table class="tbl"><thead><tr>` +
    `<th>${t('checks.name')}</th><th>${t('checks.gpu')}</th><th>${t('checks.cpu')}</th>` +
    `<th>${t('checks.detail')}</th><th></th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td>${r.name}</td><td>${msCell(r.gpuMs)}</td><td>${msCell(r.cpuMs)}</td>` +
      `<td>${r.detail}</td><td class="${r.pass ? 'hit' : ''}">${r.pass ? 'PASS' : 'FAIL'}</td></tr>`).join('') +
    '</tbody></table>';
  box.innerHTML = head + table + `<p class="note">${t('checks.note')}</p>`;
  if (state.precision) box.innerHTML += renderPrecision(state.precision);
}

function renderPrecision(rows) {
  const msCell = (v) => (v === null || v === undefined ? '—' : ms(v));
  return `<h4 class="mt">${t('checks.precision')}</h4>` +
    `<p class="note">${t('checks.precisionLead')}</p>` +
    `<table class="tbl"><thead><tr><th>${t('checks.name')}</th>` +
    `<th>${t('checks.time')}</th><th>${t('checks.detail')}</th><th></th></tr></thead><tbody>` +
    rows.map((r) => {
      let badge = 'PASS';
      let cls = 'hit';
      if (!r.pass && r.expected) { badge = t('checks.expected'); cls = 'expected'; }
      else if (!r.pass) { badge = 'FAIL'; cls = 'fail'; }
      return `<tr><td>${r.name}</td><td>${msCell(r.gpuMs ?? r.cpuMs)}</td>` +
        `<td>${r.detail}</td><td class="${cls}">${badge}</td></tr>`;
    }).join('') +
    '</tbody></table>';
}

$('run-checks').addEventListener('click', async () => {
  await readyPromise;
  if (!state.ready) { $('checks-status').textContent = t('device.unsupported'); return; }
  $('checks-status').textContent = t('checks.running');
  const t0 = performance.now();
  try {
    const rows = await runChecks(state.gpu);
    state.precision = await runPrecision(state.gpu);
    checksRan = rows;
    state.checksMs = performance.now() - t0;
    renderChecks(rows, state.checksMs);
    $('checks-status').textContent = '';
  } catch (e) {
    $('checks-status').textContent = t('single.error', { msg: e.message });
  }
});

// ---------- language ---------------------------------------------------------
function paintLangButtons() {
  document.querySelectorAll('[data-lang]').forEach((b) => {
    b.classList.toggle('active', b.dataset.lang === getLang());
  });
}
document.querySelectorAll('[data-lang]').forEach((b) => {
  b.addEventListener('click', () => {
    setLang(b.dataset.lang);
    paintLangButtons();
  });
});

window.addEventListener('nf-lang', () => {
  renderSeries();
  renderDevice();
  renderSingle();
  renderBatch();
  renderGallery();
  if (checksRan) renderChecks(checksRan, state.checksMs || 0);
  chart.setHint(t('chart.hint'));
  if (state.single) {
    const label = state.single.task === 'nn' ? t('task.nn') : t(`task.${state.single.task}`);
    chart.setData(state.single.plot, label);
  }
});

// ---------- boot -------------------------------------------------------------
window.__nf = state;   // read by the smoke tests; harmless in production
initI18n();
paintLangButtons();
apply();
renderSeries();
renderGallery();
chart.setHint(t('chart.hint'));
chart.setData(null, t('chart.empty'));
window.__chart = chart;
$('build-info').textContent = 'WebGPU';
initGpu();
