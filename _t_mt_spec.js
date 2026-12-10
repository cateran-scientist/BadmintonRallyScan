// 只取前端算出的多轨导出 spec，打印成 JSON（供命令行 curl 复现真实导出）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8868;
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_spec';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9343',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--mute-audio', '--window-size=1680,1000',
  'http://127.0.0.1:' + PORT + '/?s=' + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 400));
  return r.result.value;
};
(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9343/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(':' + PORT));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  if (!ws) throw new Error('chrome 没起来');
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result);
    }
  };
  await send('Runtime.enable');
  await sleep(7000);
  const out = await ev(`(async () => {
    document.getElementById('v').currentTime = 60;
    await new Promise(r => setTimeout(r, 1500));
    tickTracks(true);
    const sp = clipTracksPayload(60, 66);
    return {tracks: D.tracks.length, n: sp ? sp.tracks.length : 0, layout: sp && sp.layout,
            area: D.layoutArea, cellsOnScreen: (D.layoutCells||[]).map(c=>c.slice(0,4))};
  })()`);
  console.log(JSON.stringify(out));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
