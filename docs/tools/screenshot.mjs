// Screenshot helper: captures the page for a visual check.
//   node tools/screenshot.mjs [url] [out.png] [width] [height]
import { spawn } from 'node:child_process';
import { setTimeout as sleep } from 'node:timers/promises';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const URL_ARG = process.argv[2] || 'http://127.0.0.1:8765/index.html';
const OUT = process.argv[3] || 'screenshot.png';
const W = Number(process.argv[4] || 1280);
const H = Number(process.argv[5] || 2400);
const EXPR = process.argv[6] || '';
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9336;
const profile = mkdtempSync(join(tmpdir(), 'nf-shot-'));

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

try {
  const p = await page();
  const ws = new WebSocket(p.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  const call = rpc(ws);
  await call('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await sleep(3500);
  if (EXPR) {
    await call('Runtime.evaluate', { expression: EXPR, awaitPromise: true, returnByValue: true });
    await sleep(800);
  }
  const shot = await call('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true });
  writeFileSync(OUT, Buffer.from(shot.data, 'base64'));
  console.log('saved', OUT);
  ws.close();
} catch (e) {
  console.error('screenshot failed:', e.message);
  process.exitCode = 3;
} finally {
  chrome.kill();
}
