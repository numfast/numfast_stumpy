// UI smoke test: drives the real page, clicks what a visitor clicks, and
// reads what the page shows. Language-independent (uses state hooks).
//
//   node tools/ui-check.mjs

import { spawn } from 'node:child_process';
import { setTimeout as sleep } from 'node:timers/promises';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const URL_ARG = process.argv[2] || 'http://127.0.0.1:8765/index.html';
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9334;
const profile = mkdtempSync(join(tmpdir(), 'nf-ui-'));

const chrome = spawn(CHROME, [
  '--headless=new', '--enable-unsafe-webgpu', '--enable-features=Vulkan',
  '--disable-gpu-sandbox', '--no-first-run', '--no-default-browser-check',
  `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, URL_ARG,
], { stdio: 'ignore' });

async function page() {
  for (let i = 0; i < 80; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const p = list.find((t) => t.type === 'page' && t.url.startsWith('http'));
      if (p) return p;
    } catch { /* not up */ }
    await sleep(250);
  }
  throw new Error('devtools not reachable');
}

function rpc(ws) {
  let id = 0;
  const pending = new Map();
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      if (m.error) reject(new Error(m.error.message));
      else resolve(m.result);
    }
  });
  return (method, params = {}) => new Promise((resolve, reject) => {
    const mid = ++id;
    pending.set(mid, { resolve, reject });
    ws.send(JSON.stringify({ id: mid, method, params }));
  });
}

const script = `(async () => {
  const wait = (fn, ms = 90000) => new Promise((res, rej) => {
    const t0 = Date.now();
    const tick = () => {
      let v = null;
      try { v = fn(); } catch (e) { v = null; }
      if (v) return res(v);
      if (Date.now() - t0 > ms) return rej(new Error('timeout waiting'));
      setTimeout(tick, 150);
    };
    tick();
  });

  await wait(() => window.__nf && window.__nf.gpu && document.querySelectorAll('#device-info > div').length >= 5);
  const device = document.getElementById('device-info').textContent;

  // language switch must actually change the copy and survive a click back
  document.querySelector('[data-lang="en"]').click();
  await wait(() => document.documentElement.lang === 'en');
  const enTitle = document.querySelector('h1').textContent;
  document.querySelector('[data-lang="ru"]').click();
  await wait(() => document.documentElement.lang === 'ru');
  const ruTitle = document.querySelector('h1').textContent;
  const lang = { en: enTitle, ru: ruTitle };

  // 50 sensors button: must add 50 series, and a second click must not duplicate
  document.querySelector('[data-gen="batch"]').click();
  await wait(() => window.__nf.series.length === 50);
  const afterFirst = window.__nf.series.length;
  document.querySelector('[data-gen="batch"]').click();
  await new Promise((r) => setTimeout(r, 400));
  const afterSecond = window.__nf.series.length;

  // a single function on the generated series
  document.getElementById('series-select').value = '0';
  document.getElementById('window-input').value = '100';
  document.querySelector('[data-task="mass"]').click();
  await wait(() => window.__nf.single && window.__nf.single.task === 'mass');
  const single = {
    result: (document.getElementById('result-panel').textContent || '').slice(0, 220),
    resultRows: document.querySelectorAll('#result-panel tbody tr').length,
    gpu: document.getElementById('r-gpu').textContent,
    speed: document.getElementById('r-speed').textContent,
    err: document.getElementById('r-err').textContent,
    status: document.getElementById('single-status').textContent,
    stages: document.getElementById('stage-breakdown').textContent,
  };

  // chart interactions: wheel zoom shrinks the span, drag pans it
  const c = document.getElementById('plot');
  const rect = c.getBoundingClientRect();
  const spanBefore = window.__chart.x1 - window.__chart.x0;
  c.dispatchEvent(new WheelEvent('wheel', {
    deltaY: -600, clientX: rect.left + rect.width / 2, clientY: rect.top + 120,
    bubbles: true, cancelable: true,
  }));
  await new Promise((r) => setTimeout(r, 120));
  const spanAfter = window.__chart.x1 - window.__chart.x0;
  const x0Before = window.__chart.x0;
  c.dispatchEvent(new PointerEvent('pointerdown', { pointerId: 1, clientX: rect.left + 500, clientY: rect.top + 120, bubbles: true }));
  c.dispatchEvent(new PointerEvent('pointermove', { pointerId: 1, clientX: rect.left + 300, clientY: rect.top + 120, bubbles: true }));
  c.dispatchEvent(new PointerEvent('pointerup', { pointerId: 1, clientX: rect.left + 300, clientY: rect.top + 120, bubbles: true }));
  await new Promise((r) => setTimeout(r, 120));
  const x0After = window.__chart.x0;
  c.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }));
  await new Promise((r) => setTimeout(r, 120));
  const spanReset = window.__chart.x1 - window.__chart.x0;

  // clicking a position in the result panel must centre the chart on it
  const link = document.querySelector('#result-panel .jump');
  const target = Number(link.dataset.focus);
  link.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }));
  await new Promise((r) => setTimeout(r, 150));
  const jumpView = {
    target,
    x0: window.__chart.x0,
    x1: window.__chart.x1,
    span: window.__chart.x1 - window.__chart.x0,
    m: window.__nf.single.m,
  };

  // clicking a coloured tick on the rail must jump to that marker
  const plot = document.getElementById('plot');
  const prect = plot.getBoundingClientRect();
  window.__chart.x0 = 0;
  window.__chart.x1 = 1000;
  window.__chart.draw();
  const mp = window.__chart.markerPoint(1);
  plot.dispatchEvent(new PointerEvent('pointerdown', {
    pointerId: 11, clientX: prect.left + mp.x, clientY: prect.top + mp.y, bubbles: true,
  }));
  plot.dispatchEvent(new PointerEvent('pointerup', {
    pointerId: 11, clientX: prect.left + mp.x, clientY: prect.top + mp.y, bubbles: true,
  }));
  await new Promise((r) => setTimeout(r, 120));
  const rail = { start: mp.start, x0: window.__chart.x0, x1: window.__chart.x1 };

  document.querySelector('[data-task="nn"]').click();
  await wait(() => window.__nf.single && window.__nf.single.task === 'nn');
  const nn = { index: window.__nf.single.nnIndex, dist: window.__nf.single.nnDist };

  // matrix profile: full STUMP, quadratic, truncated to 30k points
  document.getElementById('window-input').value = '250';
  document.querySelector('[data-task="stump"]').click();
  await wait(() => window.__nf.single && window.__nf.single.task === 'stump', 180000);
  const stump = {
    gpu: Number(window.__nf.single.gpuMs.toFixed(1)),
    out: window.__nf.single.out,
    rows: document.querySelectorAll('#result-panel tbody tr').length,
    text: (document.getElementById('result-panel').textContent || '').slice(0, 160),
  };

  // batch vs one-by-one
  document.getElementById('batch-count').value = '6';
  document.getElementById('batch-len').value = '8000';
  document.getElementById('batch-windows').value = '50,100,200';
  document.getElementById('run-batch').click();
  await wait(() => window.__nf.batch && window.__nf.batch.tasks === 18);
  const batch = {
    resultRows: document.querySelectorAll('#batch-result tbody tr').length,
    result: (document.getElementById('batch-result').textContent || '').slice(0, 220),
    tasks: window.__nf.batch.tasks,
    total: window.__nf.batch.total,
    detail: document.getElementById('batch-detail').textContent,
  };
  document.getElementById('run-batch-one').click();
  await wait(() => window.__nf.batch.oneByOne > 0);
  batch.oneByOne = window.__nf.batch.oneByOne;

  // uploads through the real input
  const before = window.__nf.series.length;
  const csvText = await (await fetch('samples/ecg_4096.csv')).text();
  const npyBuf = await (await fetch('samples/noise_8192.npy')).arrayBuffer();
  const dt = new DataTransfer();
  dt.items.add(new File([csvText], 'ecg_4096.csv', { type: 'text/csv' }));
  dt.items.add(new File([npyBuf], 'noise_8192.npy', { type: 'application/octet-stream' }));
  const input = document.getElementById('file-input');
  input.files = dt.files;
  input.dispatchEvent(new Event('change', { bubbles: true }));
  await wait(() => window.__nf.series.length >= before + 2);
  const chips = window.__nf.series.map((s) => s.name);

  return {
    device, lang,
    sensors: { afterFirst, afterSecond },
    single, nn, stump, batch, chips,
    chart: { spanBefore, spanAfter, x0Before, x0After, spanReset },
    jump: jumpView, rail,
    galleryRows: document.querySelectorAll('#gallery tbody tr').length,
  };
})()`;

try {
  const p = await page();
  const ws = new WebSocket(p.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  const call = rpc(ws);

  // A page that is still loading can swap execution contexts mid-await;
  // retrying is cheaper than guessing when navigation settles.
  async function evalWithRetry(expression) {
    let last;
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        return await call('Runtime.evaluate', {
          expression, awaitPromise: true, returnByValue: true,
        });
      } catch (e) {
        last = e;
        if (!/context|destroyed|target/i.test(e.message)) throw e;
        await sleep(1200);
      }
    }
    throw last;
  }
  await call('Runtime.enable');
  const r = await evalWithRetry(script);
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.text + ' ' + (r.exceptionDetails.exception?.description || ''));
  const out = r.result.value;
  console.log(JSON.stringify(out, null, 1));
  const ok = out.sensors.afterFirst === 50
    && out.sensors.afterSecond === 50
    && out.single.gpu !== '—'
    && out.batch.tasks === 18
    && out.batch.oneByOne > 0
    && out.chips.includes('ecg_4096.csv')
    && out.chips.includes('noise_8192.npy')
    && out.lang.en !== out.lang.ru
    && Number(out.galleryRows) >= 2
    && out.chart.spanAfter < out.chart.spanBefore
    && Math.abs(out.chart.x0After - out.chart.x0Before) > 0.5
    && out.chart.spanReset > out.chart.spanAfter
    && out.single.resultRows > 0
    && out.stump.rows > 0 && out.stump.out > 20000
    && Math.abs((out.rail.x0 + out.rail.x1) / 2 - (out.rail.start + 125)) < 200
    && out.batch.resultRows > 0
    && Math.abs((out.jump.x0 + out.jump.x1) / 2 - (out.jump.target + out.jump.m / 2)) < out.jump.m
    && out.jump.span > out.jump.m * 0.8;
  process.exitCode = ok ? 0 : 1;
  ws.close();
} catch (e) {
  console.error('ui check failed:', e.message);
  process.exitCode = 3;
} finally {
  chrome.kill();
}
