// CDP 端到端验证新版主界面
const { spawn } = require('child_process');
const fs = require('fs');

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_app_test';
const SHOT1 = 'P:\\tracknet\\sig\\app_open.png';
const SHOT2 = 'P:\\tracknet\\sig\\app_detect.png';

const chrome = spawn(CHROME, [
  '--headless=new', '--remote-debugging-port=9335', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', '--disable-gpu', URL_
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
async function shot(path) {
  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(path, Buffer.from(s.data, 'base64'));
  return fs.statSync(path).size;
}

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9335/json/list')).json();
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
    } else if (m.method === 'Runtime.exceptionThrown') errs.push(m.params.exceptionDetails.text);
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(1200);

  // 打开视频（跳过文件对话框）
  const opened = await ev(`(async () => {
    const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})});
    const j = await r.json();
    applyOpen(j);
    return {name: j.name, duration: j.video.duration, playable: j.playable,
            manual: j.state.manual.length, auto: j.state.auto.length};
  })()`);
  console.log('1) 打开视频', JSON.stringify(opened));

  await sleep(1800);
  const init = await ev(`({span: D.span, dur: D.duration, vdur: document.getElementById('v').duration,
      vw: document.getElementById('v').videoWidth, time: document.getElementById('v').currentTime,
      lanes: D.manual.length + '/' + D.auto.length})`);
  console.log('2) 初始状态（时间轴默认全片）', JSON.stringify(init));
  console.log('   截图', await shot(SHOT1));

  // 人工标记
  const manual = await ev(`(async () => {
    document.getElementById('markBtn').click();
    const v = document.getElementById('v');
    const seek = t => new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = t; });
    await seek(95.0);
    v.dispatchEvent(new MouseEvent('mousedown', {button:0, bubbles:true}));
    await seek(99.0);
    v.dispatchEvent(new MouseEvent('mousedown', {button:2, bubbles:true}));
    await new Promise(r => setTimeout(r, 300));
    return {count: D.manual.length,
            hasNew: D.manual.some(r => Math.abs(r[0]-95) < 0.3 && Math.abs(r[1]-99) < 0.3),
            marking: D.marking, info: document.getElementById('manualInfo').textContent};
  })()`);
  console.log('3) 人工标记', JSON.stringify(manual));

  // 导出人工标记
  const exp = await ev(`(async () => {
    const r = await fetch('/api/manual/export');
    const t = await r.text();
    return {status: r.status, saved: r.headers.get('X-Saved-Path'),
            lines: t.trim().split(/\\r?\\n/).length, head: t.split(/\\r?\\n/)[0]};
  })()`);
  console.log('4) 导出人工标记', JSON.stringify(exp));

  // 自动检测（从 440s 开始）
  const det = await ev(`(async () => {
    const v = document.getElementById('v');
    await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = 440; });
    document.getElementById('detectBtn').click();
    await new Promise(r => setTimeout(r, 1000));
    return {det: D.det, progVisible: getComputedStyle(document.getElementById('prog')).display};
  })()`);
  console.log('5) 启动检测', JSON.stringify(det));

  await sleep(9000);
  const mid = await ev(`({progress: D.det.progress, processed: D.det.processed, paused: D.det.paused,
      running: D.det.running, auto: D.auto.length,
      listTop: [...document.querySelectorAll('.item')].slice(0,3).map(e => e.querySelector('.tr').textContent),
      progText: document.getElementById('progText').textContent})`);
  console.log('6) 检测进行 9s', JSON.stringify(mid));
  console.log('   截图', await shot(SHOT2));

  // 暂停 → 3s → 进度不变
  const paused = await ev(`(async () => {
    document.getElementById('pauseBtn').click();
    await new Promise(r => setTimeout(r, 400));
    const p1 = D.det.processed;
    await new Promise(r => setTimeout(r, 2500));
    return {p1, p2: D.det.processed, paused: D.det.paused,
            btn: document.getElementById('pauseBtn').textContent};
  })()`);
  console.log('7) 暂停', JSON.stringify(paused));

  await ev(`document.getElementById('pauseBtn').click()`);
  await sleep(1500);
  const resumed = await ev(`({processed: D.det.processed, paused: D.det.paused})`);
  console.log('8) 继续', JSON.stringify(resumed));

  await ev(`document.getElementById('stopBtn').click()`);
  await sleep(1200);
  const stopped = await ev(`({running: D.det.running, auto: D.auto.length,
      prog: getComputedStyle(document.getElementById('prog')).display,
      sorted: [...document.querySelectorAll('.item .dur')].slice(0,5).map(e => e.textContent)})`);
  console.log('9) 终止', JSON.stringify(stopped));

  // 位置记忆：跳 300s，刷新页面
  await ev(`const v=document.getElementById('v'); v.currentTime=300;`);
  await sleep(2600);
  await send('Page.reload');
  await sleep(4500);
  const restored = await ev(`({path: D.path, time: Math.round(document.getElementById('v').currentTime*10)/10,
      span: D.span, view0: D.view0, manual: D.manual.length, auto: D.auto.length})`);
  console.log('10) 刷新后记忆', JSON.stringify(restored));

  console.log('11) JS异常', JSON.stringify(errs));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
