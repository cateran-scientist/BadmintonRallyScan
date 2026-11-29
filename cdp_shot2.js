// 只截时间轴（含图例行），并量一下标签文字宽度是否超出左侧列
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_shot2';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9357', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9357/json/list')).json();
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
  await sleep(5000);

  const info = await ev(`(() => { const r = document.getElementById('cv').getBoundingClientRect();
      const h = document.getElementById('tlhead').getBoundingClientRect();
      ctx.font = '10.5px "Segoe UI",sans-serif';
      const w = n => Math.round(ctx.measureText(n).width);
      return {cv: {x:r.x, y:r.y, w:r.width, h:r.height}, head: {x:h.x, y:h.y, w:h.width, h:h.height},
              padl: PADL, wAutoHit: w('自动检测击球'), wFriend: w('朋友击球'),
              friend: D.fhits.length, geom: geom()}; })()`);
  console.log('布局:', JSON.stringify(info));

  await ev(`(async () => { D.view0 = 60; D.span = 30; fitCanvas(); draw(); return 1; })()`);
  await sleep(300);
  const top = Math.max(0, info.head.y - 2);
  const shot = await send('Page.captureScreenshot', {
    clip: { x: info.cv.x, y: top, width: info.cv.w, height: (info.cv.y + info.cv.h + 6 - top), scale: 1 }
  });
  require('fs').writeFileSync('sig/tl_only.png', Buffer.from(shot.data, 'base64'));
  console.log('截图 sig/tl_only.png');

  // 有信号轨道时也截一张
  await ev(`(() => { const c = document.getElementById('showSig'); c.checked = true; c.onchange({target:c});
      D.view0 = 296; D.span = 24; fitCanvas(); draw(); return 1; })()`);
  await sleep(400);
  const info2 = await ev(`(() => { const r = document.getElementById('cv').getBoundingClientRect();
      return {cv: {x:r.x, y:r.y, w:r.width, h:r.height}, head: document.getElementById('tlhead').getBoundingClientRect().y}; })()`);
  const shot2 = await send('Page.captureScreenshot', {
    clip: { x: info2.cv.x, y: Math.max(0, info2.head - 2), width: info2.cv.w,
            height: info2.cv.y + info2.cv.h + 6 - Math.max(0, info2.head - 2), scale: 1 }
  });
  require('fs').writeFileSync('sig/tl_sig.png', Buffer.from(shot2.data, 'base64'));
  console.log('截图 sig/tl_sig.png');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
