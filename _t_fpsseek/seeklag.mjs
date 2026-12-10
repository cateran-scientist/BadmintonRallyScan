// 测量「播放中按右方向键 +5s」之后主视频要多久才重新出画面。
// 用法: node seeklag.mjs http://127.0.0.1:8866/
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const PORT = 9341;
const url = process.argv[2] || 'http://127.0.0.1:8866/';
const userDir = mkdtempSync(join(tmpdir(), 'cdp-'));

const child = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${userDir}`,
  '--no-first-run', '--no-default-browser-check', '--disable-extensions',
  '--autoplay-policy=no-user-gesture-required', '--window-size=1400,900',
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

const PAGE_SCRIPT = `(() => {
  const V = document.getElementById('v');
  const out = { events: [], long: [], rafGap: [], samples: [] };
  const t0 = performance.now();
  const el = ms => +(performance.now() - t0).toFixed(0);
  const subs = () => [...document.getElementById('mtracks').children];

  // 主线程是否被长任务卡住
  try {
    new PerformanceObserver(list => {
      for (const e of list.getEntries()) out.long.push([el(), Math.round(e.duration)]);
    }).observe({ entryTypes: ['longtask'] });
  } catch (_) {}

  let last = performance.now();
  (function raf(){
    const n = performance.now();
    if (n - last > 120) out.rafGap.push([Math.round(last - t0), Math.round(n - last)]);
    last = n;
    requestAnimationFrame(raf);
  })();

  ['play','playing','pause','waiting','stalled','seeking','seeked','canplay','canplaythrough','loadeddata','error']
    .forEach(k => V.addEventListener(k, () => out.events.push([el(), 'v.' + k, +V.currentTime.toFixed(2)])));

  const sampler = setInterval(() => {
    out.samples.push({
      ms: el(), t: +V.currentTime.toFixed(2), rs: V.readyState,
      sk: V.seeking ? 1 : 0, pa: V.paused ? 1 : 0,
      rate: V.playbackRate, clk: D.clk && D.clk.on ? +D.clk.t.toFixed(2) : null,
      bw: V.buffered.length ? [+V.buffered.start(0).toFixed(1), +V.buffered.end(V.buffered.length - 1).toFixed(1)] : null,
      subs: subs().map(e => [+e.currentTime.toFixed(2), e.readyState, e.paused ? 1 : 0])
    });
  }, 100);

  window.__start = () => {
    const t = performance.now();
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', code: 'ArrowRight', bubbles: true }));
    out.pressMs = +(performance.now() - t).toFixed(0);
    out.pressAt = el();
    out.before = { t: +V.currentTime.toFixed(2), clk: D.clk && +D.clk.t.toFixed(2), blocked: D.det };
  };
  window.__stop = () => { clearInterval(sampler); return out; };

  window.__ready = () => ({
    path: D.path, rs: V.readyState, dur: V.duration,
    rate: D.rate, tracks: (D.tracks || []).length,
    clk: !!(D.clk && D.clk.on)
  });
  return true;
})()`;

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
  await sleep(2500);

  const ev = async (expr) => {
    const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
    return r.result && r.result.value;
  };

  // 注入测量脚本（等 D / video 就绪）
  let ready = null;
  for (let i = 0; i < 60; i++) {
    try {
      ready = await ev(`(typeof D !== 'undefined' && document.getElementById('v') && D.path)
        ? JSON.stringify({path: D.path, rs: document.getElementById('v').readyState,
                          dur: document.getElementById('v').duration, tracks: (D.tracks||[]).length})
        : null`);
    } catch (e) { ready = null; }
    if (ready) { ready = JSON.parse(ready); if (ready.rs >= 2) break; }
    await sleep(500);
  }
  console.log('READY', JSON.stringify(ready));
  const ok = await ev(PAGE_SCRIPT);
  if (ok !== true) { console.log('{"error":"inject failed"}'); process.exit(1); }

  // 先落到 100 s（页面上一次位置可能是片尾，会钳住）
  await ev(`seekProject(100 + OFF0())`);
  await sleep(1200);
  if (process.env.PRE === '1'){
    // 复现「修前」的老逻辑：主视频 0.20 s 硬门限（每帧都可能 seek）、副轨不看 seeking 照样改 currentTime
    await ev(`(() => {
      window.driveMain = function(force){
        if (!D.duration) return;
        const lo = mainLo(), hi = mainHi();
        if (D.clk.t < lo - 1e-3 || D.clk.t > hi - 1e-3){
          if (!video.paused){ D.selfPause = true; try { video.pause(); } catch(_){} D.selfPause = false; }
          return;
        }
        const want = Math.max(0, Math.min(D.duration, D.clk.t - lo));
        if (video.paused && (force || performance.now() - (D.clk.playTry || 0) > 300)){
          D.clk.playTry = performance.now(); video.play().catch(() => {});
        }
        if (force || Math.abs((video.currentTime || 0) - want) > 0.20){
          try { video.currentTime = want; } catch(_){}
        }
        const rate = D.rate || 1;
        if (Math.abs((video.playbackRate || 1) - rate) > 1e-3) video.playbackRate = rate;
      };
      const rawSync = syncTracks;
      window.syncTracks = function(force){
        if (!D.tracks || D.tracks.length < 2) return;
        const host = document.getElementById('mtracks');
        if (!host) return;
        const tt = phNow();
        for (let i = 1; i < D.tracks.length; i++){
          const el = host.children[i - 1], tr = D.tracks[i];
          if (!el) continue;
          const local = tt - (+tr.offset || 0);
          if (!trackVisibleAt(tr, tt) || !tr.dur){ if (!el.paused) el.pause(); continue; }
          if (force || Math.abs((el.currentTime || 0) - local) > 0.25){ try { el.currentTime = local; } catch(_){} }
          if (el.playbackRate !== (D.rate || 1)) el.playbackRate = D.rate || 1;
          const playing = projectPlaying();
          if (playing && el.paused) el.play().catch(() => {});
          if (!playing && !el.paused) el.pause();
        }
      };
      return 'pre';
    })()`);
  }
  if (process.env.PATCH === '1'){
    // 试验补丁：seek 在飞 / 还没解出画面时一律不碰 currentTime；
    // 小偏差让时钟跟着画面走，大偏差才纠正且限流
    await ev(`(() => {
      let lastSeek = 0;
      window.driveMain = function(force){
        if (!D.duration) return;
        const lo = mainLo(), hi = mainHi();
        if (D.clk.t < lo - 1e-3 || D.clk.t > hi - 1e-3){
          if (!video.paused){ D.selfPause = true; try { video.pause(); } catch(_){} D.selfPause = false; }
          return;
        }
        const want = Math.max(0, Math.min(D.duration, D.clk.t - lo));
        const now = performance.now();
        if (video.paused && (force || now - (D.clk.playTry || 0) > 300)){
          D.clk.playTry = now;
          video.play().catch(() => {});
        }
        if (video.seeking) return;
        if (video.readyState < 3) return;
        const cur = video.currentTime || 0;
        const diff = cur - want;
        if (Math.abs(diff) <= 0.60){
          if (Math.abs(diff) > 0.05 && !video.paused){ D.clk.t = cur + lo; D.clk.wall = now; }
          return;
        }
        if (now - lastSeek > 600){
          lastSeek = now;
          try { video.currentTime = want; } catch(_){}
        }
      };
      const rawSync = syncTracks;
      window.syncTracks = function(force){
        if (!force){
          const host = document.getElementById('mtracks');
          for (let i = 1; i < D.tracks.length; i++){
            const el = host.children[i-1];
            if (el && el.seeking) return;
          }
        }
        return rawSync(force);
      };
      return 'patched';
    })()`);
  }
  // 可选：先切速度（RATE=0.25）
  if (process.env.RATE) { await ev(`setRate(${process.env.RATE})`); await sleep(800); }
  // 开始播放（用户动作：空格）
  await ev(`document.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', code: 'Space', bubbles: true }))`);
  await sleep(2500);
  const pre = await ev(`JSON.stringify({t: +document.getElementById('v').currentTime.toFixed(2),
      paused: document.getElementById('v').paused, clk: !!(D.clk&&D.clk.on),
      rate: D.rate, rs: document.getElementById('v').readyState})`);
  console.log('BEFORE_PRESS', pre);

  await ev('window.__start()');
  const presses = Math.max(1, +(process.env.PRESSES || 1));
  for (let i = 1; i < presses; i++){ await sleep(800); await ev('window.__start()'); }
  await sleep(6000);
  const res = await ev('JSON.stringify(window.__stop())');
  console.log('RESULT', res);  try { child.kill(); } catch (_) {}
  try { rmSync(userDir, { recursive: true, force: true }); } catch (_) {}
  process.exit(0);
})().catch(e => { console.error('ERR', e.message); try { child.kill(); } catch (_) {} process.exit(1); });
