// Headless check: drives Chrome over CDP, waits for the self-test JSON,
// prints it, and exits non-zero if any check failed.
//
//   node tools/headless-check.mjs [url]

import { spawn } from 'node:child_process';
import { setTimeout as sleep } from 'node:timers/promises';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const URL_ARG = process.argv[2] || 'http://127.0.0.1:8765/test/selftest.html';
const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9333;

const profile = mkdtempSync(join(tmpdir(), 'nf-chrome-'));

const chrome = spawn(CHROME, [
  '--headless=new',
  '--enable-unsafe-webgpu',
  '--enable-features=Vulkan',
  '--disable-gpu-sandbox',
  '--no-first-run',
  '--no-default-browser-check',
  `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${profile}`,
  URL_ARG,
], { stdio: 'ignore' });

async function targets() {
  for (let i = 0; i < 60; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${PORT}/json/list`);
      const list = await res.json();
      const page = list.find((t) => t.type === 'page' && t.url.startsWith('http'));
      if (page) return page;
    } catch {
      /* not up yet */
    }
    await sleep(250);
  }
  throw new Error('Chrome DevTools endpoint did not come up');
}

function rpc(ws) {
  let id = 0;
  const pending = new Map();
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message));
      else resolve(msg.result);
    }
  });
  return (method, params = {}) => new Promise((resolve, reject) => {
    const mid = ++id;
    pending.set(mid, { resolve, reject });
    ws.send(JSON.stringify({ id: mid, method, params }));
  });
}

try {
  const page = await targets();
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve, { once: true });
    ws.addEventListener('error', reject, { once: true });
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

  const expr = `(async () => {
    const el = document.getElementById('out');
    for (let i = 0; i < 240; i++) {
      const t = el ? el.textContent.trim() : '';
      if (t.startsWith('{')) return t;
      await new Promise(r => setTimeout(r, 250));
    }
    return 'TIMEOUT: ' + (el ? el.textContent.slice(0, 300) : 'no element');
  })()`;

  const res = await call('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  const text = res.result?.value ?? '';
  if (text.startsWith('TIMEOUT')) {
    console.error(text);
    process.exitCode = 2;
  } else {
    const parsed = JSON.parse(text);
    console.log(JSON.stringify(parsed, null, 1));
    process.exitCode = parsed.ok ? 0 : 1;
  }
  ws.close();
} catch (e) {
  console.error('headless check failed:', e.message);
  process.exitCode = 3;
} finally {
  chrome.kill();
}
