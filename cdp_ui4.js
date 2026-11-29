// 量空闲态两个标签的几何，确认居中对齐
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_ui4';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9374', '--user-data-dir=' + UD,
  '--no-first-run', '--mute-audio', '--hide-scrollbars', '--window-size=1680,1000',
  'http://127.0.0.1:8766/?t=' + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 400));
  return r.result.value;
};
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9374/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8766'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); } };
  await send('Runtime.enable');
  for (let i = 0; i < 40; i++) { if (await ev('!!(D.path&&D.duration)').catch(() => false)) break; await sleep(400); }
  await ev('video.pause(); video.currentTime = 24.63; 1'); await sleep(700);
  console.log('IDLE', JSON.stringify(await ev(`(() => {
    const r = e => { const b = e.getBoundingClientRect(); const c = getComputedStyle(e);
      return { l: +b.left.toFixed(1), r: +b.right.toFixed(1), w: +b.width.toFixed(1), h: +b.height.toFixed(1), pad: c.padding, minW: c.minWidth }; };
    return { lives: r($('lives')), man: r($('liveMan')), auto: r($('liveAuto')),
      manIcon: r($('liveMan').querySelector('.ico')), autoIcon: r($('liveAuto').querySelector('.ico')) };
  })()`), null, 1));
  await ev('video.currentTime = 9.33; 1'); await sleep(700);
  console.log('RALLY', JSON.stringify(await ev(`(() => {
    const r = e => { const b = e.getBoundingClientRect(); return { l: +b.left.toFixed(1), r: +b.right.toFixed(1), w: +b.width.toFixed(1) }; };
    return { man: r($('liveMan')), auto: r($('liveAuto')), manIcon: r($('liveMan').querySelector('.ico')) };
  })()`), null, 1));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
