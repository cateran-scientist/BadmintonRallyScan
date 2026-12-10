// 临时：看时间轴视频轨缩略图长什么样（只读，不改状态）
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_thumb_shot';
const BASE = process.env.BASE || 'http://127.0.0.1:8766';
const CDP_PORT = '9394';
const OUT = process.env.OUT || 'P:/tracknet/.screenshots/thumb_before.png';
const SPAN = +(process.env.SPAN || 120);
const VIEW0 = +(process.env.VIEW0 || 0);
let chrome = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
};

(async () => {
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--hide-scrollbars', '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('127.0.0.1:' + BASE.split(':')[2]));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  if (!ws) throw new Error('连不上 Chrome 调试端口');
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
  };
  await send('Runtime.enable'); await send('Page.enable');
  for (let i = 0; i < 90; i++) { if (await ev('!!(D.path && D.duration)').catch(() => false)) break; await sleep(400); }
  for (let i = 0; i < 90; i++) { if (await ev('video.readyState >= 2').catch(() => false)) break; await sleep(400); }
  await sleep(1200);
  console.log('视频:', await ev('D.name'), '轨道:', await ev('D.tracks.length'));
  console.log('crop0:', await ev('JSON.stringify(cropBoxOfFor(D.tracks[0], 60))'),
              'aspect0:', await ev('trackAspect(D.tracks[0], 60).toFixed(3)'));
  console.log('crop1:', await ev('JSON.stringify(cropBoxOfFor(D.tracks[1], 60))'),
              'aspect1:', await ev('trackAspect(D.tracks[1], 60).toFixed(3)'));
  await ev(`(()=>{D.span=${SPAN};D.view0=${VIEW0};clampView();draw();return [D.view0,D.span]})()`);
  for (let i = 0; i < 120; i++) {
    await sleep(500);
    const busy = await ev('(TH_QUEUE.length || 0) + (TH_FLY || 0)');
    if (!busy) break;
  }
  console.log('缩略图缓存:', await ev('THUMBS.size'), '在飞:', await ev('TH_FLY'), '队列:', await ev('TH_QUEUE.length'));
  console.log('视图:', await ev('[D.view0,D.span,D.duration,tlRange()].join(" | ")'));
  console.log('轨道行几何:', await ev('JSON.stringify(geom().tracks)'));
  const r = await ev('(()=>{const b=cv.getBoundingClientRect();return {x:b.x+window.scrollX,y:b.y+window.scrollY,w:b.width,h:b.height}})()');
  console.log('时间轴画布:', JSON.stringify(r));
  const clipH = Math.min(r.h, 260);
  const shot = await send('Page.captureScreenshot', { format: 'png',
    clip: { x: r.x, y: r.y, width: r.w, height: clipH, scale: 2 } });
  fs.writeFileSync(OUT, Buffer.from(shot.data, 'base64'));
  console.log('已写', OUT);
  chrome.kill();
  process.exit(0);
})().catch(e => { console.error('出错:', e); try { chrome && chrome.kill(); } catch (_) {} process.exit(2); });
