// 8873 第二轮：① 删副轨仍然正常 ② 只剩一条轨道时点垃圾桶被拒绝
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8873/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\_t_trm_ui2';
const PORT = 9372;
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + PORT,
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(e) {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
}
async function clickRow(i) {
  const pt = await ev(`(() => {
    const G = geom(); const r = cv.getBoundingClientRect();
    const R = trkCtrlRects(${i}); const ln = G.tracks[${i}];
    return {x: r.left + R.del[0] + R.del[1]/2, y: r.top + ln.y + ln.h/2};
  })()`);
  for (const type of ['mousePressed', 'mouseReleased']) {
    await send('Input.dispatchMouseEvent', { type, x: pt.x, y: pt.y, button: 'left', clickCount: 1 });
    await sleep(60);
  }
  return pt;
}
(async () => {
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8873'));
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
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(7000);
  await ev(`window.__err=[];window.addEventListener('error',e=>window.__err.push(String(e.message)));` +
           `window.__toast=''; const _t=window.toast; window.toast=(m,d)=>{window.__toast=m;_t(m,d);};` +
           `window.confirm=()=>true; 1`);

  console.log('START ' + await ev(`JSON.stringify({n:D.tracks.length,names:D.tracks.map(t=>t.name)})`));

  // ① 删副轨（第 2 行）
  await clickRow(1);
  await sleep(1500);
  console.log('DEL-SUB ' + await ev(`JSON.stringify({n:D.tracks.length,names:D.tracks.map(t=>t.name),
    path:D.path, toast:window.__toast, err:window.__err})`));

  // ② 只剩主轨时再点垃圾桶：应当被拒绝（不弹确认框、不改状态）
  const before = await ev(`JSON.stringify({path:D.path,n:D.tracks.length})`);
  await clickRow(0);
  await sleep(1200);
  console.log('DEL-LAST-before ' + before);
  console.log('DEL-LAST-after  ' + await ev(`JSON.stringify({path:D.path,n:D.tracks.length,
    toast:window.__toast, err:window.__err})`));

  const s = await ev(`(async () => { const r = await (await fetch('/api/state')).json();
    return JSON.stringify({path:r.path, n:r.tracks.length, tracks:r.tracks.map(t=>t.name)}); })()`);
  console.log('SERVER ' + s);
  chrome.kill();
  process.exit(0);
})().catch(e => { console.log('ERR ' + e.message); chrome.kill(); process.exit(2); });
