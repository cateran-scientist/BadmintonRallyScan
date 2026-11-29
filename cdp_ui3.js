// 截一张「不在回合里」的画面，确认图标仍在、文字淡出、宽度不跳
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_ui3';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9373', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--hide-scrollbars', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9373/json/list')).json();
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
  for (let i = 0; i < 40; i++) {
    if (await ev(`!!(D.path && D.duration && listSorted().length)`).catch(() => false)) break;
    await sleep(400);
  }
  await sleep(1000);
  // 先量「回合内」宽度，再量「回合外」宽度
  const inRally = await ev(`(() => { const g=effectiveRallies()[0]; return (g.start+g.end)/2; })()`);
  await ev(`video.pause(); video.currentTime=${inRally}; 1`); await sleep(700);
  const wOn = await ev(`[$('liveMan').getBoundingClientRect().width, $('liveAuto').getBoundingClientRect().width]`);
  await ev(`video.currentTime=24.63; 1`); await sleep(700);
  const wOff = await ev(`[$('liveMan').getBoundingClientRect().width, $('liveAuto').getBoundingClientRect().width]`);
  console.log('宽度 回合内/回合外:', JSON.stringify(wOn), JSON.stringify(wOff));
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/sig/ui3_idle.png', Buffer.from(shot.data, 'base64'));
  console.log('截图: sig/ui3_idle.png');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
