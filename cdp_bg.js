// 验证「正常播放时后台自动检测」：用 pilot3min.mp4（独立状态），不污染 annot.mp4
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_bg';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9353', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(e) {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
}
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9353/json/list')).json();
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
  await sleep(4500);

  // 换到 pilot3min.mp4
  await ev(`(async () => {
    const j = await (await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path:'P:\\\\tracknet\\\\pilot3min.mp4'})})).json();
    applyOpen(j); return {name: j.name, dur: j.video.duration};
  })()`);
  await sleep(2500);
  console.log('当前视频:', JSON.stringify(await ev(`({name: D.name, dur: D.duration, friend: D.fhits.length, auto: D.auto.length})`)));

  // 从 20s 开始正常播放
  await ev(`(async () => { D.det = null; D.detectedUntil = 0;
      video.currentTime = 20; await video.play().catch(()=>{}); return 1; })()`);
  await sleep(1200);
  const a = await ev(`({running: !!(D.det && D.det.running), follow: D.follow, t: +video.currentTime.toFixed(1),
      proc: D.det ? +D.det.processed.toFixed(1) : null, paused: video.paused})`);
  await sleep(3000);
  const b = await ev(`({running: !!(D.det && D.det.running), follow: D.follow, t: +video.currentTime.toFixed(1),
      proc: D.det ? +D.det.processed.toFixed(1) : null, paused: video.paused,
      auto: D.auto.length, hits: D.ahits.length})`);
  console.log('播放 1.2s:', JSON.stringify(a));
  console.log('播放 4.2s:', JSON.stringify(b));

  await ev(`fetch('/api/detect/stop',{method:'POST'}).catch(()=>0)`);
  await sleep(700);
  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/bg_detect.png', Buffer.from(shot.data, 'base64'));

  // 复原到 annot.mp4
  await ev(`(async () => {
    const j = await (await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})})).json();
    applyOpen(j); return j.name;
  })()`);
  await sleep(1500);
  console.log('已复原:', JSON.stringify(await ev(`({name: D.name, auto: D.auto.length, manual: D.manual.length, friend: D.fhits.length})`)));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
