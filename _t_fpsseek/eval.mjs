// 通用小工具：无头 Chrome 打开 url，跑一段异步 JS（文件内容），打印返回值。
// 用法：node eval.mjs <url> <expr.js>
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9334;
const url = process.argv[2];
const expr = readFileSync(process.argv[3], 'utf8');
const userDir = mkdtempSync(join(tmpdir(), 'cdp-'));

const child = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${userDir}`,
  '--no-first-run', '--no-default-browser-check', '--disable-extensions',
  '--autoplay-policy=no-user-gesture-required', '--window-size=1280,800', 'about:blank'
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
function send(method, params = {}) {
  const msg = { id: ++id, method, params };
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
  const r = await send('Runtime.evaluate', {
    expression: expr, awaitPromise: true, returnByValue: true, allowUnsafeEvalBlockedByCSP: false
  });
  if (r.exceptionDetails) {
    console.log('EXCEPTION ' + JSON.stringify(r.exceptionDetails.exception || r.exceptionDetails));
  } else {
    console.log(typeof r.result.value === 'string' ? r.result.value : JSON.stringify(r.result.value));
  }
  try { child.kill(); } catch (_) {}
  try { rmSync(userDir, { recursive: true, force: true }); } catch (_) {}
  process.exit(0);
})().catch(e => { console.error('ERR', e.message); try { child.kill(); } catch (_) {} process.exit(1); });
