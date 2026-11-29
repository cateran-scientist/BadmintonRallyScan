// 验证：朋友击球行 / 跳过回合间 / 使用人工标注 / 播放时后台检测
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_new';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9351', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(e) {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 400));
  return r.result.value;
}
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9351/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8766'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(5000);

  console.log('载入:', JSON.stringify(await ev(`({open: !!D.path, friend: D.fhits.length,
      auto: D.auto.length, manual: D.manual.length, geom: geom()})`)));

  // 1) 朋友击球行：放大到 60-90s 截图
  await ev(`(async () => { D.view0 = 60; D.span = 30; fitCanvas(); draw(); return 1; })()`);
  await sleep(300);
  let shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/new_lanes.png', Buffer.from(shot.data, 'base64'));

  // 2) 使用人工标注
  const before = await ev(`({n: document.querySelectorAll('.item').length, cnt: document.getElementById('listCount').textContent})`);
  await ev(`(() => { const c = document.getElementById('useManual'); c.checked = true; c.onchange({target:c}); return 1; })()`);
  await sleep(400);
  const after = await ev(`({n: document.querySelectorAll('.item').length, cnt: document.getElementById('listCount').textContent,
      man: document.querySelectorAll('.item .badge').length,
      samples: effectiveRallies().slice(0,4).map(g => [g.start.toFixed(1), g.end.toFixed(1), g.src])})`);
  console.log('列表 关/开 人工标注:', JSON.stringify(before), '→', JSON.stringify(after));

  // 3) 跳过回合间：找一个空档，播放后应跳到下一个回合起点
  await ev(`(() => { const c = document.getElementById('useManual'); c.checked = false; c.onchange({target:c}); return 1; })()`);
  await sleep(300);
  const plan = await ev(`(() => { const rs = effectiveRallies().filter(g => g.src === 'auto');
      const g = rs.find(x => x.start > 300); return {next: g.start, from: Math.max(0, g.start - 25)}; })()`);
  await ev(`(async () => { const c = document.getElementById('skipIdle'); c.checked = true; c.onchange({target:c});
      D.playTo = null; video.currentTime = ${plan.from}; await video.play().catch(()=>{}); return 1; })()`);
  await sleep(1800);
  const jumped = await ev(`({t: +video.currentTime.toFixed(2)})`);
  console.log('空档起播:', JSON.stringify(plan), '→ 1.8s 后', JSON.stringify(jumped),
    '差值', (jumped.t - plan.next).toFixed(2));

  // 4) 后台检测：播放中应自动起检测，且画面不被抢
  await sleep(1500);
  const det = await ev(`({running: !!(D.det && D.det.running), follow: D.follow,
      t: +video.currentTime.toFixed(1), proc: D.det ? +D.det.processed.toFixed(1) : null,
      paused: video.paused})`);
  await sleep(2500);
  const det2 = await ev(`({t: +video.currentTime.toFixed(1), proc: D.det ? +D.det.processed.toFixed(1) : null,
      running: !!(D.det && D.det.running), paused: video.paused})`);
  console.log('后台检测 2.5s 前:', JSON.stringify(det), '→ 后:', JSON.stringify(det2));

  // 关掉检测，避免长时间占用
  await ev(`fetch('/api/detect/stop',{method:'POST'}).catch(()=>0)`);
  await sleep(600);

  shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/new_ui.png', Buffer.from(shot.data, 'base64'));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
