// CDP 端到端验证：检测跟随 / 比赛中叠加 / 点击回合播放 / 分享导出 / 连续点击标记
const { spawn } = require('child_process');
const fs = require('fs');

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8790/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_app_test';
const SHOT = 'P:\\tracknet\\sig\\app_v2.png';

const chrome = spawn(CHROME, [
  '--headless=new', '--remote-debugging-port=9336', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9336/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('127.0.0.1:8790'));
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
  await sleep(1500);

  // 打开视频（跳过文件对话框）
  const opened = await ev(`(async () => {
    const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})});
    const j = await r.json();
    applyOpen(j);
    return {name: j.name, duration: j.video.duration, playable: j.playable,
            manual: j.state.manual.length, auto: j.state.auto.length, det: j.state.detectedUntil};
  })()`);
  console.log('1) 打开视频', JSON.stringify(opened));
  await sleep(2500);

  // 帧计数：requestVideoFrameCallback
  await ev(`(() => { window.__f = 0;
     const v = document.getElementById('v');
     const cb = () => { window.__f++; v.requestVideoFrameCallback(cb); };
     v.requestVideoFrameCallback(cb); return true; })()`);

  // 清空 + 整片检测
  const start = await ev(`(async () => {
    const r = await fetch('/api/detect/clear', {method:'POST'}); await r.json();
    D.auto = []; D.detectedUntil = 0; renderList(); renderDetMemo(); draw();
    document.getElementById('detectBtn').click();
    await new Promise(r => setTimeout(r, 1500));
    return {det: D.det, follow: D.follow, paused: document.getElementById('v').paused,
            t: document.getElementById('v').currentTime, frames: window.__f};
  })()`);
  console.log('2) 启动整片检测', JSON.stringify(start));

  const samples = [];
  for (let i = 0; i < 10; i++) {
    await sleep(3000);
    samples.push(await ev(`({t: Math.round(document.getElementById('v').currentTime*10)/10,
        proc: D.det && D.det.processed, f: window.__f,
        live: getComputedStyle(document.getElementById('live')).display,
        auto: D.auto.length, pct: D.det ? Math.round(D.det.progress*100) : -1})`));
  }
  console.log('3) 检测过程采样');
  samples.forEach((s, i) => console.log('   ' + (i + 1) + ') ' + JSON.stringify(s)));
  const moved = samples[samples.length - 1].t - samples[0].t;
  const frames = samples[samples.length - 1].f - samples[0].f;
  console.log('   画面推进 ' + moved.toFixed(1) + 's，新增解码帧 ' + frames);
  console.log('   比赛中曾出现: ' + samples.some(s => s.live !== 'none'));

  // 等检测结束
  for (let i = 0; i < 90; i++) {
    const st = await ev(`({run: !!(D.det && D.det.running), auto: D.auto.length,
        until: D.detectedUntil, pct: D.det ? D.det.progress : -1})`);
    if (!st.run) { console.log('4) 检测结束', JSON.stringify(st)); break; }
    await sleep(2000);
  }
  await sleep(1500);

  const res = await ev(`(() => {
    const s = D.auto.slice().sort((a,b)=>a.start-b.start);
    let overlap = 0;
    for (let i=1;i<s.length;i++) if (s[i].start < s[i-1].end - 0.01) overlap++;
    return {n: s.length, overlap, list: [...document.querySelectorAll('.item')].length,
            first: s.slice(0,3).map(g=>[+g.start.toFixed(1), +g.end.toFixed(1)]),
            last: s.slice(-2).map(g=>[+g.start.toFixed(1), +g.end.toFixed(1)]),
            manual: D.manual.length, memo: document.getElementById('detMemo').textContent};
  })()`);
  console.log('5) 结果', JSON.stringify(res));
  const shotSize = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(SHOT, Buffer.from(shotSize.data, 'base64'));

  // 点击列表第一行 → 播放 → 自动停
  const clickPlay = await ev(`(async () => {
    const g = D.auto.slice().sort((a,b)=>rallyScore(b)-rallyScore(a))[0];
    document.querySelector('.item').click();
    await new Promise(r => setTimeout(r, 1200));
    return {want: [g.start, g.end], t: document.getElementById('v').currentTime,
            paused: document.getElementById('v').paused, playTo: D.playTo};
  })()`);
  console.log('6) 点击回合播放', JSON.stringify(clickPlay));
  let stopped = null;
  for (let i = 0; i < 40; i++) {
    await sleep(1000);
    stopped = await ev(`({t: document.getElementById('v').currentTime,
        paused: document.getElementById('v').paused, playTo: D.playTo})`);
    if (stopped.paused) break;
  }
  console.log('7) 播放到回合末自动停', JSON.stringify(stopped));

  // 连续左键 / 连续右键
  const mark = await ev(`(async () => {
    const v = document.getElementById('v');
    const seek = t => new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = t; });
    const before = D.manual.length;
    document.getElementById('markBtn').click();
    await seek(200.0); v.dispatchEvent(new MouseEvent('mousedown', {button:0, bubbles:true}));
    await seek(202.0); v.dispatchEvent(new MouseEvent('mousedown', {button:0, bubbles:true}));
    await seek(204.0); v.dispatchEvent(new MouseEvent('mousedown', {button:0, bubbles:true}));
    const pending = D.pending;
    await seek(210.0); v.dispatchEvent(new MouseEvent('mousedown', {button:2, bubbles:true}));
    const afterEnd = (D.manual.find(r => Math.abs(r[0]-204) < 0.05) || []).slice();
    await seek(212.0); v.dispatchEvent(new MouseEvent('mousedown', {button:2, bubbles:true}));
    await seek(214.0); v.dispatchEvent(new MouseEvent('mousedown', {button:2, bubbles:true}));
    const afterRight = (D.manual.find(r => Math.abs(r[0]-204) < 0.05) || []).slice();
    document.getElementById('markBtn').click();
    return {before, pending, afterEnd, afterRight, count: D.manual.length,
            tail: D.manual.slice(-2), info: document.getElementById('manualInfo').textContent};
  })()`);
  console.log('8) 连续左/右键', JSON.stringify(mark));

  // 分享（右键菜单第一项之后的分享项）
  const share = await ev(`(async () => {
    const g = D.auto.slice().sort((a,b)=>rallyScore(b)-rallyScore(a))[0];
    const el = document.querySelector('.item');
    el.dispatchEvent(new MouseEvent('contextmenu', {bubbles:true, clientX:200, clientY:300}));
    await new Promise(r => setTimeout(r, 300));
    const items = [...document.querySelectorAll('#menu div')].map(d => d.textContent);
    const shareEl = [...document.querySelectorAll('#menu div')].find(d => d.textContent.includes('分享'));
    shareEl.click();
    return {menu: items, g: [g.start, g.end]};
  })()`);
  console.log('9) 右键菜单', JSON.stringify(share));
  let clip = null;
  for (let i = 0; i < 60; i++) {
    await sleep(1000);
    clip = await ev(`({sharing: D.sharing, toast: document.getElementById('toast').textContent,
       paths: Object.keys(D.clipPaths)})`);
    if (!clip.sharing) break;
  }
  console.log('10) 分享结果', JSON.stringify(clip));

  console.log('11) JS异常', JSON.stringify(errs.slice(0, 5)));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
