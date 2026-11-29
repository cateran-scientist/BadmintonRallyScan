// 验证：右键时间轴「标记击球」行 → 标记干扰（负样本），并验证再次左键点掉
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_neg';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9349', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9349/json/list')).json();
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

  // 放大到 555-575，右键点在 566.0 处
  await ev(`(async () => { D.view0 = 552; D.span = 26; fitCanvas(); draw(); return 1; })()`);
  const box = await ev(`(() => { const r = document.getElementById('cv').getBoundingClientRect();
      const G = geom(); return {x: r.x, y: r.y, laneY: G.mhit.y + G.mhit.h/2}; })()`);
  const x566 = await ev(`xOf(566.0)`);
  const px = Math.round(box.x + x566), py = Math.round(box.y + box.laneY);
  for (const type of ['mousePressed', 'mouseReleased']) {
    await send('Input.dispatchMouseEvent', { type, x: px, y: py, button: 'right', clickCount: 1, buttons: 2 });
  }
  await sleep(500);
  console.log('右键后:', JSON.stringify(await ev(`({neg: D.nhits.slice(), hits: D.mhits.length, info: document.getElementById('hitInfo').textContent})`)));
  console.log('服务端:', JSON.stringify(await ev(`(async () => { const s = await (await fetch('/api/state')).json(); return {neg: s.neg_hits, hits: s.hits.length}; })()`)));

  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/neg_ui.png', Buffer.from(shot.data, 'base64'));

  // 再左键点同一处 → 删掉
  for (const type of ['mousePressed', 'mouseReleased']) {
    await send('Input.dispatchMouseEvent', { type, x: px, y: py, button: 'left', clickCount: 1 });
  }
  await sleep(500);
  console.log('左键删除后:', JSON.stringify(await ev(`({neg: D.nhits.length, info: document.getElementById('hitInfo').textContent})`)));
  console.log('截图 sig/neg_ui.png');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
