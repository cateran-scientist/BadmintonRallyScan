// 只读核对：真实 8766 服务上的新界面（不写任何标注数据）
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_final';
const PORT = process.env.PORT || 8766;
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9378', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9378/json/list')).json();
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
  console.log('== 真实服务 ==', JSON.stringify(await ev(`(() => ({
    path: D.path && D.path.split(/[\\\\/]/).pop(), dur: D.duration,
    mhits: D.mhits.length, lands: D.lands.length,
    rows: [...document.querySelectorAll('#sideTop .grp .row.modes')].map(r => r.textContent.replace(/\\s+/g,' ').trim()),
    legend: [...document.querySelectorAll('#tlhead span')].map(s => s.textContent.trim()).filter(Boolean),
    geomLand: !!geom().land, geomFhit: !!geom().fhit,
    sig: { hits: D.hits.length, motion: D.motion.length }
  }))()`), null, 1));
  await ev(`(() => { $('showSig').checked = true; $('showSig').dispatchEvent(new Event('change')); return 1; })()`);
  await sleep(700);
  console.log('== 勾上信号轨道 ==', JSON.stringify(await ev('({showSig: D.showSig, hits: D.hits.length, motion: D.motion.length})')));
  await ev('D.span = 90; D.view0 = 0; D.viewAuto = false; draw(); 1');
  await sleep(300);
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/_shot_final.png', Buffer.from(shot.data, 'base64'));
  console.log('== 控制台错误 ==', errors.length, JSON.stringify(errors.slice(0, 5)));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message, JSON.stringify(errors.slice(0, 5))); chrome.kill(); process.exit(1); });
