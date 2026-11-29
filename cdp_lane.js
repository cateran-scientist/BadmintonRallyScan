// 只读检查：时间轴「标记击球 / 自动检测击球」两行 + 标签是否完整显示（不改任何状态）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_lane';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9347', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9347/json/list')).json();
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

  console.log('载入:', JSON.stringify(await ev(`({open: !!D.path, m: D.mhits.length, a: D.ahits.length, man: D.manual.length, auto: D.auto.length})`)));
  // 放大到 285-345s，这里有自动检测回合
  await ev(`(async () => { D.view0 = 285; D.span = 60; fitCanvas(); draw(); return 1; })()`);
  await sleep(400);
  console.log('轨道几何:', JSON.stringify(await ev(`({mhit: geom().mhit, ahit: geom().ahit, padl: PADL})`)));
  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/lane_ui.png', Buffer.from(shot.data, 'base64'));
  console.log('截图 sig/lane_ui.png');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
