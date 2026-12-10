// 截一张「新号登场闪电」的局部放大图，人工看一眼形状
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_bolt_shot';
const BASE = 'http://127.0.0.1:8866';
const CDP_PORT = '9394';
let chrome = null, ws = null, id = 0;
const pend = new Map();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
(async () => {
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--hide-scrollbars', '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  let page = null;
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
      page = l.find(t => t.type === 'page' && t.url.includes('8866'));
      if (page) break;
    } catch (e) {}
    await sleep(300);
  }
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => { const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); } };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(2500);
  for (let i = 0; i < 60; i++) { if (await ev('typeof applyOpen === "function"')) break; await sleep(300); }
  await ev(`(async () => {
    const info = await (await fetch('/api/open', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})})).json();
    if (!info.cancelled){ applyOpen(info); setProject(null); }
    return 1; })()`);
  for (let i = 0; i < 80; i++) { if (await ev('!!D.path && video.readyState >= 2')) break; await sleep(300); }
  await ev(`DBG.pose=[false,true]; saveDbg(); ensurePoseExp(); applyPeopleAlgo(); 1`);
  for (let i = 0; i < 60; i++) { if (await ev('!!(D.pexp && D.pexp.people && D.pexp.people.ylp640_256)')) break; await sleep(400); }
  await sleep(800);
  // 选一个框大一点的号（框高 > 0.25）好看清
  const pick = JSON.parse(await ev(`(() => {
    const tr = ensureVariantTracks('ylp640_256');
    const m = trackFirstSeen(tr);
    const cands = [];
    for (const [k, t] of m){
      if (t < 6 || t > 300) continue;
      const ti = rowIndexAt(tr.tracks, t);
      if (ti < 0) continue;
      const e = (tr.tracks[ti][1]||[]).find(q => String(q[0]) === String(k));
      if (!e) continue;
      const b = e[4].bbox;
      cands.push({id: e[0], t, b, ti, h: b[3]-b[1]});
    }
    cands.sort((a, b) => b.h - a.h);
    return JSON.stringify(cands[0] || {});
  })()`));
  console.log('取号：' + JSON.stringify(pick));
  if (!pick.id) throw new Error('没有合适的大框号');
  await ev(`new Promise(res => { video.addEventListener('seeked', res, {once:true}); video.currentTime = ${pick.t}; setTimeout(res, 3000); })`);
  await sleep(500);
  await ev('drawDbgOverlay(); 1');
  await sleep(150);
  const r = JSON.parse(await ev(`(() => { const r = dbgCv.getBoundingClientRect();
    const b = ${JSON.stringify(pick.b)};
    return JSON.stringify({left:r.left + b[0]*r.width, top:r.top + b[1]*r.height,
      w:(b[2]-b[0])*r.width, h:(b[3]-b[1])*r.height, vw:r.width, vh:r.height}); })()`));
  console.log('框屏幕像素：' + JSON.stringify(r));
  const pad = Math.max(30, r.w * 0.8);
  const shot = await send('Page.captureScreenshot', { format: 'png', clip: {
    x: Math.max(0, r.left - pad), y: Math.max(0, r.top - pad * 0.5),
    width: r.w + pad * 2, height: r.h + pad, scale: 4 } });
  fs.writeFileSync('sig/bolt_preview.png', Buffer.from(shot.data, 'base64'));
  // 对照：1.6 秒后同位置
  await ev(`new Promise(res => { video.addEventListener('seeked', res, {once:true}); video.currentTime = ${pick.t + 1.6}; setTimeout(res, 3000); })`);
  await sleep(500); await ev('drawDbgOverlay(); 1'); await sleep(150);
  const shot2 = await send('Page.captureScreenshot', { format: 'png', clip: {
    x: Math.max(0, r.left - pad), y: Math.max(0, r.top - pad * 0.5),
    width: r.w + pad * 2, height: r.h + pad, scale: 4 } });
  fs.writeFileSync('sig/bolt_after.png', Buffer.from(shot2.data, 'base64'));
  console.log('已存 sig/bolt_preview.png / sig/bolt_after.png');
  ws.close(); chrome.kill();
  setTimeout(() => process.exit(0), 300);
})().catch(e => { console.error('截图失败：' + e.message); try { chrome && chrome.kill(); } catch (_) {} process.exit(2); });
