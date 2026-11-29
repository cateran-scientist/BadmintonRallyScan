// 验证：标记击球按钮 / 时间轴击球行 / 自动检测击球行
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8791/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_hits';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9345', '--user-data-dir=' + UD,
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
const seek = t => ev(`(async () => {
  const v = document.getElementById('v');
  if (Math.abs(v.currentTime - ${t}) < 0.05) return true;
  await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = ${t}; setTimeout(r, 1500); });
  return true; })()`);

(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9345/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8791'));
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
  await sleep(4000);

  // 1) 按钮标三拍（含一拍照常间隔）
  for (const t of [10.0, 12.5, 300.25]) {
    await seek(t);
    await ev(`document.getElementById('hitBtn').click()`);
    await sleep(250);
  }
  console.log('按钮标记后:', JSON.stringify(await ev(`({n: D.mhits.length, list: D.mhits.slice(0,5), info: document.getElementById('hitInfo').textContent})`)));

  // 2) 时间轴「标记击球」行点击加拍 / 再点同一位置删拍
  const box = await ev(`(() => { const r = document.getElementById('cv').getBoundingClientRect();
      const G = geom(); return {x: r.x, y: r.y, w: r.width, h: r.height, laneY: G.mhit.y + G.mhit.h/2}; })()`);
  const xOf20 = await ev(`(xOf(20))`);
  await send('Input.dispatchMouseEvent', {type: 'mousePressed', x: Math.round(box.x + xOf20), y: Math.round(box.y + box.laneY), button: 'left', clickCount: 1});
  await send('Input.dispatchMouseEvent', {type: 'mouseReleased', x: Math.round(box.x + xOf20), y: Math.round(box.y + box.laneY), button: 'left', clickCount: 1});
  await sleep(300);
  const afterAdd = await ev(`D.mhits.slice()`);
  await send('Input.dispatchMouseEvent', {type: 'mousePressed', x: Math.round(box.x + xOf20), y: Math.round(box.y + box.laneY), button: 'left', clickCount: 1});
  await send('Input.dispatchMouseEvent', {type: 'mouseReleased', x: Math.round(box.x + xOf20), y: Math.round(box.y + box.laneY), button: 'left', clickCount: 1});
  await sleep(300);
  const afterDel = await ev(`D.mhits.slice()`);
  console.log('时间轴加拍后:', JSON.stringify(afterAdd), '再点一次删除后:', JSON.stringify(afterDel));

  // 3) 服务端是否存下来
  await sleep(600);
  const st = await ev(`(async () => (await (await fetch('/api/state')).json()).hits)()`);
  console.log('服务端 hits:', JSON.stringify(st));

  // 4) 跑一段真实检测，看「自动检测击球」行
  await seek(0);
  await ev(`document.getElementById('detectBtn').click()`);
  await sleep(22000);
  const auto = await ev(`({n: D.ahits.length, first: D.ahits.slice(0,6), running: D.det && D.det.running})`);
  console.log('自动击球:', JSON.stringify(auto));
  await ev(`fetch('/api/detect/stop',{method:'POST'}).catch(()=>0)`);
  await sleep(800);

  // 5) 放大到 0-60s 截图
  await ev(`(async () => { D.view0 = 0; D.span = 60; D.follow = false; fitCanvas(); draw(); return 1; })()`);
  await sleep(500);
  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/hits_ui.png', Buffer.from(shot.data, 'base64'));
  console.log('截图 sig/hits_ui.png');
  chrome.kill();
  process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
