// 自检：YLP640 勾选框/轨道下线后，页面仍正常、只剩 2 条 px 轨道（只读，不点任何标注按钮）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_poseoff';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9388', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--mute-audio', '--hide-scrollbars',
  '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map(); const errors = [];
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(e) {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
}
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9388/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8766'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { pending.get(m.id).res(m.result); pending.delete(m.id); }
    if (m.method === 'Runtime.exceptionThrown') errors.push(JSON.stringify(m.params.exceptionDetails).slice(0, 300));
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') errors.push(m.params.entry.text.slice(0, 300));
  };
  await send('Runtime.enable'); await send('Log.enable');
  await sleep(2500);
  const out = await ev(`(() => {
    const pose = [...document.querySelectorAll('input[id^=dbgPose]')].map(el => el.id + '=' + el.closest('label').textContent.trim());
    const g = geom();
    const lanes = g.px.map(l => l.idx + ':' + l.y + '/' + l.h);
    const before = parseFloat(cv.style.height) || 0;
    return { pose, poseOn: JSON.stringify(POSE_ON), lanes, axis: g.axis, cvH: before,
             spec: g.spec.y + '+' + g.spec.h, mix: g.mix.y,
             labelText: POSE_META.map(m => m.key + (m.off ? '(off)' : '')) };
  })()`);
  console.log('--- 静态结构 ---');
  console.log(JSON.stringify(out, null, 1));
  // 勾上 +YLP320，看有没有抛异常（只走 debug 绘制，不动标注）
  const after = await ev(`(async () => {
    const el = document.getElementById('dbgPose1');
    el.checked = true; el.onchange();
    await new Promise(r => setTimeout(r, 1200));
    return { pose: JSON.stringify(DBG.pose), pxLanes: geom().px.length, cvH: cv.style.height };
  })()`);
  console.log('--- 勾选 +YLP320 后 ---');
  console.log(JSON.stringify(after, null, 1));
  console.log('--- 页面错误 ---');
  console.log(errors.length ? errors.join('\n') : '（无）');
  chrome.kill();
  process.exit(0);
})().catch(e => { console.error('FAIL', e); try{ chrome.kill(); }catch(_){} process.exit(1); });
