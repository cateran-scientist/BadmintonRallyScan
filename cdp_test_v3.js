// CDP 验证 v3：从当前位置检测 / 比赛中跟随 / 人工标记新语义
const { spawn } = require('child_process');
const fs = require('fs');

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_app_test3';
const SHOT = 'P:\\tracknet\\sig\\app_v3.png';

const chrome = spawn(CHROME, [
  '--headless=new', '--remote-debugging-port=9337', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', URL_
], { stdio: 'ignore' });

const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map(); const errs = [];
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(expr) {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 700));
  return r.result.value;
}

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9337/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('127.0.0.1:8766'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result);
    } else if (m.method === 'Runtime.exceptionThrown') {
      errs.push(m.params.exceptionDetails.text + ' ' + (m.params.exceptionDetails.exception || {}).description);
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(2500);
  await ev(`(async () => {
    const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})});
    applyOpen(await r.json()); return true; })()`);
  await sleep(2000);

  // ---- 1. 从当前位置开始检测 ----
  const st1 = await ev(`(async () => {
    const v = document.getElementById('v');
    await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = 100; });
    window.__f = 0;
    const cb = () => { window.__f++; v.requestVideoFrameCallback(cb); };
    v.requestVideoFrameCallback(cb);
    document.getElementById('detectBtn').click();
    await new Promise(r => setTimeout(r, 1500));
    return {head: Math.round(v.currentTime*10)/10, det: D.det && D.det.start,
            buttons: [...document.querySelectorAll('#sideTop button')].map(b=>b.textContent.trim())};
  })()`);
  console.log('1) 从当前位置检测', JSON.stringify(st1));

  // ---- 2. 采样：画面跟随 + 比赛中标签 + 绿色条 ----
  const samples = [];
  for (let i = 0; i < 12; i++) {
    await sleep(2000);
    samples.push(await ev(`({t: Math.round(document.getElementById('v').currentTime*10)/10,
      proc: D.det && D.det.processed, f: window.__f, rally: D.det && D.det.in_rally,
      live: document.getElementById('live').textContent,
      shown: getComputedStyle(document.getElementById('live')).display,
      auto: D.auto.length, liveSeg: D.det && D.det.live})`));
  }
  samples.forEach((s, i) => console.log('   ' + (i+1) + ') ' + JSON.stringify(s)));
  console.log('2) 画面推进 ' + (samples[samples.length-1].t - samples[0].t).toFixed(1) +
              's，新增帧 ' + (samples[samples.length-1].f - samples[0].f) +
              '，标签 ' + JSON.stringify([...new Set(samples.map(s=>s.live))]));

  await ev(`fetch('/api/detect/stop', {method:'POST'})`);
  await sleep(2500);

  // ---- 3. 人工标记新语义 ----
  const mark = await ev(`(async () => {
    const v = document.getElementById('v');
    const seek = t => new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = t; });
    const stage = document.getElementById('stage');
    const left = async t => { await seek(t); stage.dispatchEvent(new MouseEvent('mousedown', {button:0, bubbles:true})); };
    const right = async t => { await seek(t); stage.dispatchEvent(new MouseEvent('mousedown', {button:2, bubbles:true})); };
    const before = D.manual.map(r => r.slice());
    document.getElementById('markBtn').click();
    const out = {};

    // a) 回合内左键 → 改该回合开始（199.31-216.49）
    await left(204.0);
    out.a = D.manual.find(r => Math.abs(r[1]-216.49) < 0.2).slice();

    // b) 回合前空隙左键 → 改下一回合开始（放 190 → 178.66-187.89 的下一回合 199.31）
    await left(195.0);
    out.b = D.manual.find(r => Math.abs(r[1]-216.49) < 0.2).slice();

    // c) 回合内右键 → 改该回合结束
    await right(210.0);
    out.c = D.manual.find(r => Math.abs(r[0]-195) < 0.2).slice();

    // d) 回合后空隙右键 → 改上一回合结束
    await right(220.0);
    out.d = D.manual.find(r => Math.abs(r[0]-195) < 0.2).slice();

    // e) 最后一个回合之后左键 → 新建 pending；右键收尾
    const last = D.manual[D.manual.length-1].slice();
    await left(596.0);
    out.pending = D.pending;
    await right(599.0);
    out.e = D.manual[D.manual.length-1].slice();
    out.lastBefore = last;

    // f) 标记模式下 "人工标记：比赛中"
    await seek((out.e[0] + out.e[1]) / 2);
    await new Promise(r => setTimeout(r, 300));
    out.liveText = document.getElementById('live').textContent;
    out.liveShown = getComputedStyle(document.getElementById('live')).display;

    document.getElementById('markBtn').click();
    out.countBefore = before.length;
    out.count = D.manual.length;
    window.__before = before;
    return out;
  })()`);
  console.log('3) 人工标记', JSON.stringify(mark));

  const shot = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(SHOT, Buffer.from(shot.data, 'base64'));

  // 还原人工标记
  const restored = await ev(`(async () => {
    D.manual = window.__before.map(r => r.slice());
    await fetch('/api/manual', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({manual: D.manual})});
    renderManualInfo(); renderList(); draw();
    return D.manual.length; })()`);
  console.log('4) 已还原人工标记条数', restored);
  console.log('5) JS异常', JSON.stringify(errs.slice(0, 5)));

  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
