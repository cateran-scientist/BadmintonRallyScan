// 补充验证：拖动第一轨时标注轨道跟随 / 时钟与整体 UI 一致性
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8867;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_c4b';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9355',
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
      const l = await (await fetch('http://127.0.0.1:9355/json/list')).json();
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
    D.tracks.forEach(t => { t.on = true; }); D.layoutLock = null;
    // 取一个人标击球/机标事件的时间做参照
    const t0 = 12.3;
    D.tracks[0].offset = 0; draw();
    const x0 = xOf(t0);
    D.tracks[0].offset = 37.5; draw();
    const x1 = xOf(t0);
    const pxPerSec = (W - PADL - PADR) / D.span;
    // 时钟：主轨偏移后播放头/视频本地时间的关系
    D.tracks[0].offset = 0; seekProject(20);
    await new Promise(x => setTimeout(x, 400));
    projectPlay(); await new Promise(x => setTimeout(x, 900));
    const ph1 = D.ph == null ? -1 : D.ph;
    const a = {ph: +(+ph1).toFixed(2), vt: +(+video.currentTime).toFixed(2)};
    D.tracks[0].offset = 30;                 // 播放中拖动主轨
    await new Promise(x => setTimeout(x, 1200));
    const b = {ph: +(+D.ph).toFixed(2), vt: +(+video.currentTime).toFixed(2), clk: D.clk.on};
    projectPause();
    D.tracks[0].offset = 0; seekProject(20); applyLayout(); draw();
    return { span: D.span, W: W, t0: +t0.toFixed(2), dx: +(x1 - x0).toFixed(1), want: +(37.5 * pxPerSec).toFixed(1),
             pxPerSec: +pxPerSec.toFixed(2), a, b };
  })()`);
  console.log('拖动第一轨', JSON.stringify(r));
  await sleep(600);
  const shot = await send('Page.captureScreenshot', {format: 'png'});
  require('fs').writeFileSync('sig/mt_c4b.png', Buffer.from(shot.data, 'base64'));
  console.log('errs', errs.length, errs.slice(0, 3));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e); process.exit(1); });
