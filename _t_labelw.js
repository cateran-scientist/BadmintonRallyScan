// 量一下轨道标签的实际宽度，确认没压到画图区（PADL=78）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_tl_ui';
const BASE = process.env.BASE || 'http://127.0.0.1:8856';
const CDP_PORT = '9397';
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => (await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true })).result.value;
(async () => {
  const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--mute-audio', '--hide-scrollbars',
    '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8856'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pend.has(d.id)) { const p = pend.get(d.id); pend.delete(d.id); d.error ? p.rej(new Error(JSON.stringify(d.error))) : p.res(d.result); } };
  await send('Runtime.enable');
  await sleep(2500);
  console.log(await ev(`(() => {
    ctx.save();
    ctx.font = '11.5px "Segoe UI",sans-serif';
    const a = ctx.measureText('机标击球（画面）').width;
    ctx.font = '10.5px "Segoe UI",sans-serif';
    const b = ctx.measureText('机标击球（声音）').width;
    ctx.restore();
    return 'vhit=' + a.toFixed(1) + 'px  ahit=' + b.toFixed(1) + 'px  PADL=' + PADL;
  })()`));
  ws.close(); chrome.kill();
})();
