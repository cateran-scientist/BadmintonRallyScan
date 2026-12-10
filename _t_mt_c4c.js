// 补充验证：回合播放换算成项目时间（含第一轨偏移）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8867;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_c4c';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9356',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1010', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map(); const errs = [];
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) return { __err: JSON.stringify(r.exceptionDetails).slice(0, 400) };
  return r.result.value;
};
(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9356/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(':' + PORT));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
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
  await sleep(6500);

  const r = await ev(`(async () => {
    if (!D.path){
      const rr = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: 'P:\\\\tracknet\\\\annot.mp4'})});
      applyOpen(await rr.json());
      await new Promise(x => setTimeout(x, 4000));
    }
    D.tracks.forEach(t => { t.on = true; });
    D.tracks[0].offset = 25; D.layoutLock = null;
    const g = {start: 40, end: 43, duration: 3};
    D.curList = null;
    playOne(g, g.start);
    await new Promise(x => setTimeout(x, 600));
    const a = {ph: +(+D.ph).toFixed(2), vt: +(+video.currentTime).toFixed(2),
               playTo: +(+D.playTo).toFixed(2), clk: D.clk.on,
               label: document.getElementById('vtime').textContent};
    await new Promise(x => setTimeout(x, 3200));
    const b = {ph: +(+D.ph).toFixed(2), vt: +(+video.currentTime).toFixed(2),
               playTo: D.playTo, clk: D.clk.on, playing: projectPlaying()};
    D.tracks[0].offset = 0; D.playTo = null; seekProject(0);
    return {a, b};
  })()`);
  console.log('回合播放（第一轨偏移 25s）', JSON.stringify(r));
  console.log('errs', errs.length, errs.slice(0, 3));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e); process.exit(1); });
