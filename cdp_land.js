// 验证：人标球落模式 / 时间轴轨道 / 信号轨道
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_land';
const PORT = process.env.PORT || 8830;
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9376', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9376/json/list')).json();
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
  await send('Runtime.enable');
  await send('Page.enable');
  for (let i = 0; i < 60; i++) { if (await ev('!!(D.path&&D.duration)').catch(() => false)) break; await sleep(500); }
  console.log('== 打开视频 ==', JSON.stringify(await ev('({path: !!D.path, dur: D.duration, mhits: D.mhits.length, lands: D.lands.length})')));

  // 1) 界面结构
  console.log('== 人标面板结构 ==', JSON.stringify(await ev(`(() => {
    const rows = [...document.querySelectorAll('#sideTop .grp .row.modes')].map(r => r.textContent.replace(/\\s+/g,' ').trim());
    const legend = [...document.querySelectorAll('#tlhead span')].map(s => s.textContent.trim()).filter(Boolean);
    return { rows, legend, hasLand: !!$('landMode'), hasClearLand: !!$('clearLandBtn'),
             landInfo: $('landInfo').textContent, geomLand: !!geom().land, geomFhit: !!geom().fhit };
  })()`), null, 1));

  // 2) 勾选人标球落 → 点画面记一个 → 再点一次撤销
  await ev(`(() => { $('landMode').checked = true; $('landMode').dispatchEvent(new Event('change')); return 1; })()`);
  console.log('== 模式互斥 ==', JSON.stringify(await ev('({land: D.landMode, hit: D.hitMode, mark: D.marking, tip: $("markTip").textContent})')));
  await ev('video.pause(); video.currentTime = 30.0; 1'); await sleep(900);
  await ev(`(() => { const s = $('stage'); const r = s.getBoundingClientRect();
    s.dispatchEvent(new MouseEvent('mousedown', {bubbles:true, button:0, clientX:r.left+r.width/2, clientY:r.top+r.height/2})); return 1; })()`);
  await sleep(300);
  console.log('== 点画面记球落 ==', JSON.stringify(await ev('({lands: D.lands, info: $("landInfo").textContent})')));
  await ev(`(() => { const s = $('stage'); const r = s.getBoundingClientRect();
    s.dispatchEvent(new MouseEvent('mousedown', {bubbles:true, button:0, clientX:r.left+r.width/2, clientY:r.top+r.height/2})); return 1; })()`);
  await sleep(300);
  console.log('== 再点一次撤销 ==', JSON.stringify(await ev('({lands: D.lands, info: $("landInfo").textContent})')));
  // 3) 快捷键 L
  await ev('video.currentTime = 31.0; 1'); await sleep(700);
  await ev(`(() => { document.dispatchEvent(new KeyboardEvent('keydown', {key:'l', bubbles:true})); return 1; })()`);
  await sleep(300);
  console.log('== L 快捷键 ==', JSON.stringify(await ev('({lands: D.lands})')));
  // 4) 清除
  await ev(`(() => { window.confirm = () => true; $('clearLandBtn').click(); return 1; })()`);
  await sleep(400);
  console.log('== 清除 ==', JSON.stringify(await ev('({lands: D.lands, info: $("landInfo").textContent})')));

  // 5) 信号轨道：先看服务端缓存
  console.log('== /api/signal（检测前）==', JSON.stringify(await ev(`fetch('/api/signal').then(r=>r.json()).then(j=>({n_hit:j.n_hit, n_mot:j.n_mot, saved:j.saved}))`)));
  // 跑 12 秒检测，看信号轨道有没有数据
  await ev(`fetch('/api/detect/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({from:0})}).then(r=>r.json())`);
  await sleep(15000);
  console.log('== 检测中（前端）==', JSON.stringify(await ev('({hits: D.hits.length, motion: D.motion.length})')));
  await ev(`fetch('/api/detect/stop',{method:'POST'}).then(r=>r.json())`);
  await sleep(2500);
  console.log('== /api/signal（检测后）==', JSON.stringify(await ev(`fetch('/api/signal').then(r=>r.json()).then(j=>({n_hit:j.n_hit, n_mot:j.n_mot, saved:j.saved}))`)));
  await ev(`(() => { $('showSig').checked = true; $('showSig').dispatchEvent(new Event('change')); return 1; })()`);
  await sleep(500);
  console.log('== 勾上显示信号轨道 ==', JSON.stringify(await ev('({showSig: D.showSig, hits: D.hits.length, motion: D.motion.length})')));

  // 6) 截图
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/_shot_land.png', Buffer.from(shot.data, 'base64'));
  console.log('== 控制台错误 ==', errors.length, JSON.stringify(errors.slice(0, 6)));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message, JSON.stringify(errors.slice(0, 6))); chrome.kill(); process.exit(1); });
