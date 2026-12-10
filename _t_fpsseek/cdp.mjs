// 用 CDP 驱动无头 Chrome 打开测试页，等它跑完，取回测量结果。
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9333;
const url = process.argv[2] || 'http://127.0.0.1:8899/t.html?fps=30';
const userDir = mkdtempSync(join(tmpdir(), 'cdp-'));

const child = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${userDir}`,
  '--no-first-run', '--no-default-browser-check', '--disable-extensions',
  '--autoplay-policy=no-user-gesture-required', '--window-size=700,500',
  'about:blank'
], { stdio: 'ignore' });

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function waitVersion() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${PORT}/json/version`);
      if (r.ok) return await r.json();
    } catch (_) {}
    await sleep(200);
  }
  throw new Error('chrome devtools 没起来');
}

let ws, id = 0;
const pending = new Map();
function send(method, params = {}, sessionId) {
  const msg = { id: ++id, method, params };
  if (sessionId) msg.sessionId = sessionId;
  ws.send(JSON.stringify(msg));
  return new Promise((res, rej) => pending.set(msg.id, { res, rej }));
}

(async () => {
  await waitVersion();
  const created = await (await fetch(
    `http://127.0.0.1:${PORT}/json/new?${encodeURIComponent(url)}`, { method: 'PUT' })).json();
  ws = new WebSocket(created.webSocketDebuggerUrl);
  await new Promise(r => ws.addEventListener('open', r, { once: true }));
  ws.addEventListener('message', ev => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id);
      if (m.error) p.rej(new Error(JSON.stringify(m.error))); else p.res(m.result);
    }
  });
  await send('Runtime.enable');
  await send('Page.enable');

  let res = null;
  for (let i = 0; i < 120; i++) {
    await sleep(1000);
    const r = await send('Runtime.evaluate', {
      expression: 'JSON.stringify({done: !!window.__done, res: window.__res || null})',
      returnByValue: true
    });
    const v = JSON.parse(r.result.value || '{}');
    if (v.done) { res = v.res; break; }
  }
  console.log(res ? JSON.stringify(res) : '{"error":"timeout"}');
  try { child.kill(); } catch (_) {}
  try { rmSync(userDir, { recursive: true, force: true }); } catch (_) {}
  process.exit(0);
})().catch(e => { console.error('ERR', e.message); try { child.kill(); } catch (_) {} process.exit(1); });
