// Debug helper: opens the page, collects console errors and evaluates an
// expression. Used when a smoke test times out.
import { spawn } from 'node:child_process';
import { setTimeout as sleep } from 'node:timers/promises';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const URL_ARG = process.argv[2] || 'http://127.0.0.1:8765/index.html';
const EXPR = process.argv[3] || 'document.body.innerText.slice(0, 2000)';
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9335;
const profile = mkdtempSync(join(tmpdir(), 'nf-dbg-'));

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
  const events = [];
  ws.addEventListener('message', (ev) => {
    const m = JSON.parse(ev.data);
    if (m.method === 'Runtime.consoleAPICalled') {
      events.push(m.params.args.map((a) => a.value ?? a.description).join(' '));
    }
    if (m.method === 'Runtime.exceptionThrown') {
      events.push('EXCEPTION ' + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
    }
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      if (m.error) reject(new Error(m.error.message));
      else resolve(m.result);
    }
  });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const mid = ++id;
    pending.set(mid, { resolve, reject });
    ws.send(JSON.stringify({ id: mid, method, params }));
  });
  return { call, events };
}

try {
  const p = await page();
  const ws = new WebSocket(p.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener('open', res, { once: true });
    ws.addEventListener('error', rej, { once: true });
  });
  const { call, events } = rpc(ws);
  await call('Runtime.enable');
  await sleep(4000);
  const r = await call('Runtime.evaluate', { expression: EXPR, awaitPromise: true, returnByValue: true });
  console.log('--- value ---');
  console.log(JSON.stringify(r.result?.value ?? r, null, 1).slice(0, 4000));
  console.log('--- console ---');
  console.log(events.join('\n').slice(0, 3000));
  ws.close();
} catch (e) {
  console.error('debug failed:', e.message);
  process.exitCode = 3;
} finally {
  chrome.kill();
}
