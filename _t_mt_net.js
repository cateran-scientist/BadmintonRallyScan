// 用 CDP Network 域看清 8868 首屏到底在等什么：谁占了连接、/video 何时开始/结束
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = Number(process.argv[2] || 8868);
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_net';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9340',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1000', 'http://127.0.0.1:' + PORT + '/?n=' + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const reqs = new Map();
const rows = [];

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9340/json/list')).json();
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
      return;
    }
    const p = m.params || {};
    if (m.method === 'Network.requestWillBeSent') {
      const u = p.request.url;
      const short = u.replace('http://127.0.0.1:' + PORT, '');
      if (short.indexOf('/api/') === 0 || short.indexOf('/video') === 0){
        reqs.set(p.requestId, { short: short.slice(0, 70), t0: p.timestamp, r: null });
      }
    } else if (m.method === 'Network.responseReceived') {
      const o = reqs.get(p.requestId); if (o) o.r = p.response.status + ' ' + (p.response.headers['Content-Length'] || '?');
    } else if (m.method === 'Network.loadingFinished' || m.method === 'Network.loadingFailed') {
      const o = reqs.get(p.requestId);
      if (o){
        rows.push({u: o.short, st: o.r || (m.method === 'Network.loadingFailed' ? 'FAIL ' + (p.errorText || '') : '?'),
          s: +o.t0.toFixed(3), ms: Math.round((p.timestamp - o.t0) * 1000),
          enc: p.encodedDataLength});
      }
    }
  };
  await send('Network.enable', { maxTotalBufferSize: 20000000 });
  await send('Runtime.enable');
  await sleep(12000);
  const st = await send('Runtime.evaluate', { expression: `({path: D.path, tr: D.tracks.length,
     rs: document.getElementById('v').readyState, ns: document.getElementById('v').networkState,
     vw: document.getElementById('v').videoWidth, cur: document.getElementById('v').currentTime,
     thumbs: THUMBS.size, fly: TH_FLY, q: TH_QUEUE.length})`, returnByValue: true });
  console.log('页面状态', JSON.stringify(st.result.value));
  // 没结束的（一直挂着）也要看到：它们才是占连接的嫌疑
  for (const [id_, o] of reqs) {
    if (!rows.some(r => r.s === +o.t0.toFixed(3) && r.u === o.short))
      rows.push({u: o.short, st: (o.r || 'NO-RESPONSE'), s: +o.t0.toFixed(3), ms: -1, enc: -1});
  }
  rows.sort((a, b) => a.s - b.s);
  const t00 = rows.length ? rows[0].s : 0;
  for (const r of rows) console.log((r.s - t00).toFixed(3).padStart(7), String(r.ms).padStart(6) + 'ms',
    String(r.enc).padStart(8), r.st.padEnd(16), r.u);
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
