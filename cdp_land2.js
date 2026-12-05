// 验证 2：机标检测时信号轨道实时上轴 + 勾选时自动从服务端回读 + 截图
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_land2';
const PORT = process.env.PORT || 8830;
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9377', '--user-data-dir=' + UD,
  '--no-first-run', '--mute-audio', '--hide-scrollbars', '--window-size=1680,1000',
  `http://127.0.0.1:${PORT}/?t=` + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map(); const errors = [];
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
(async () => {
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9377/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(String(PORT)));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
    if (m.method === 'Runtime.exceptionThrown') errors.push('EXC ' + JSON.stringify(m.params.exceptionDetails).slice(0, 300));
    if (m.method === 'Runtime.consoleAPICalled' && (m.params.type === 'error' || m.params.type === 'warning'))
      errors.push(m.params.type + ' ' + (m.params.args || []).map(a => a.value || a.description || '').join(' ').slice(0, 200));
  };
  await send('Runtime.enable'); await send('Page.enable');
  for (let i = 0; i < 60; i++) { if (await ev('!!(D.path&&D.duration)').catch(() => false)) break; await sleep(500); }

  // 1) 打开页面时自动回读服务端存的信号轨道
  console.log('== 打开页面后（自动回读）==', JSON.stringify(await ev('({hits: D.hits.length, motion: D.motion.length})')));

  // 2) 标三个球落（走页面内部的加标记逻辑）
  await ev(`(() => { [12.5, 30.25, 45.75].forEach(t => { video.currentTime = t; markLandNow(); }); return 1; })()`);
  await sleep(400);
  console.log('== 球落标记 ==', JSON.stringify(await ev('({lands: D.lands, info: $("landInfo").textContent})')));

  // 3) 页面自带的机标检测（后台模式），看信号轨道是否实时上轴
  await ev(`(() => { $('showSig').checked = true; $('showSig').dispatchEvent(new Event('change')); return 1; })()`);
  await sleep(800);
  console.log('== 勾上信号轨道 ==', JSON.stringify(await ev('({showSig: D.showSig, hits: D.hits.length, motion: D.motion.length})')));
  await ev('startDetect({bg:true}); 1');
  await sleep(14000);
  console.log('== 检测中（实时增量）==', JSON.stringify(await ev('({hits: D.hits.length, motion: D.motion.length, seen: D.seen})')));
  await ev(`fetch('/api/detect/stop',{method:'POST'}).then(r=>r.json())`);
  await sleep(2500);

  // 4) 缩到前 90 秒，让信号轨道和球落都看得清
  await ev('D.span = 90; D.view0 = 0; D.viewAuto = false; draw(); 1');
  await sleep(400);
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/_shot_land.png', Buffer.from(shot.data, 'base64'));
  const box = await ev(`(() => { const r = $('tlbox').getBoundingClientRect(); return {x:r.left, y:r.top, w:r.width, h:r.height}; })()`);
  const shot2 = await send('Page.captureScreenshot', { format: 'png', clip: { x: box.x, y: box.y, width: box.w, height: box.h, scale: 1.4 } });
  fs.writeFileSync('P:/tracknet/_shot_timeline.png', Buffer.from(shot2.data, 'base64'));
  console.log('== 控制台错误 ==', errors.length, JSON.stringify(errors.slice(0, 6)));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message, JSON.stringify(errors.slice(0, 6))); chrome.kill(); process.exit(1); });
