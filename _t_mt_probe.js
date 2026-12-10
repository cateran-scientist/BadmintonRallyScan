// 对比：8766（旧服务）与 8868（支线）在同一个 headless 里能否加载视频
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const sleep = ms => new Promise(r => setTimeout(r, ms));
let id = 0, ws = null; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) return {ERR: JSON.stringify(r.exceptionDetails).slice(0, 300)};
  return r.result.value;
};

async function probe(url, tag){
  const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_probe_' + tag + '_' + Date.now();
  const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9341',
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
    '--autoplay-policy=no-user-gesture-required', '--mute-audio',
    '--window-size=1200,800', url], { stdio: 'ignore' });
  for (let i = 0; i < 40; i++){
    try{
      const l = await (await fetch('http://127.0.0.1:9341/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.indexOf(tag) >= 0) || l.find(t => t.type === 'page');
      if (p){ ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    }catch(e){}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)){ const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
  };
  await send('Runtime.enable');
  await sleep(9000);
  const out = await ev(`(async () => {
    const v = document.getElementById('v');
    const r = {path: (typeof D !== 'undefined' && D.path) || null, tracks: (typeof D !== 'undefined' && D.tracks ? D.tracks.length : -1),
      src: (v.src || '').slice(-28), rs: v.readyState, ns: v.networkState,
      vw: v.videoWidth, dur: isFinite(v.duration) ? +v.duration.toFixed(2) : null,
      err: v.error ? v.error.code : 0};
    const t0 = performance.now();
    try{
      const f = await fetch(v.src, {headers: {Range: 'bytes=0-1023'}});
      const b = await f.arrayBuffer();
      r.fetch = {st: f.status, len: b.byteLength, ms: Math.round(performance.now() - t0)};
    }catch(e){ r.fetch = {err: String(e).slice(0, 120)}; }
    await new Promise(x => setTimeout(x, 6000));
    r.rs2 = v.readyState; r.vw2 = v.videoWidth;
    return r;
  })()`);
  ws.close(); chrome.kill();
  return out;
}

(async () => {
  console.log('8766', JSON.stringify(await probe('http://127.0.0.1:8766/?tag=8766', '8766')));
  await sleep(500);
  console.log('8868', JSON.stringify(await probe('http://127.0.0.1:8868/?tag=8868', '8868')));
  process.exit(0);
})().catch(e => { console.error('FAIL', e.message); process.exit(1); });
