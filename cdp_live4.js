// 真实播放路径验证：7.1-11.6 处自动+人工同时比赛，检查球拍是否按击球点闪
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_live4';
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
  await sleep(4500);

  await ev(`(() => { D.auto = D.auto; video.currentTime = 7.0; video.play(); return 1; })()`);
  const rows = [];
  for (let i = 0; i < 34; i++) {
    rows.push(await ev(`(() => { const r = id => document.getElementById(id).classList.contains('show');
      return [ +video.currentTime.toFixed(2), document.getElementById('liveMan').classList.contains('on') ? 1 : 0,
               document.getElementById('liveAuto').classList.contains('on') ? 1 : 0,
               r('manRacket') ? 1 : 0, r('autoRacket') ? 1 : 0 ]; })()`));
    await sleep(130);
  }
  console.log('t     man auto mRacket aRacket');
  for (const r of rows) console.log(String(r[0]).padEnd(6), r[1], '  ', r[2], '  ', r[3], '      ', r[4]);
  await ev(`video.pause(); 1`);
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
