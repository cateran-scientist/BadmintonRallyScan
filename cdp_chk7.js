// 验证「跳过回合间」用的是 ±1s 之后的时间，「跳过<5s」也作用于跳过
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_chk7';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9363', '--user-data-dir=' + UD,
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
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9363/json/list')).json();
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

  // 找 22-42s 这段空档
  console.log('回合:', JSON.stringify(await ev(`effectiveRallies().filter(g=>g.start>10&&g.start<50).map(g=>[+g.start.toFixed(2),+g.end.toFixed(2)])`)));

  await ev(`D.skipShort=false; D.skipIdle=true; video.pause(); video.currentTime = 30; 1`);
  await sleep(300);
  await ev(`video.play(); 1`);
  await sleep(1200);
  console.log('[跳过回合间] 从 30s 起播 →', JSON.stringify(await ev(`({t:+video.currentTime.toFixed(2), paused: video.paused})`)));

  // 关掉跳过，看 <5s 回合是否会被单独跳过
  const shortOne = await ev(`effectiveRallies().filter(g => g.end-g.start<5).slice(0,3).map(g=>[+g.start.toFixed(2),+g.end.toFixed(2)])`);
  console.log('<5s 回合前三:', JSON.stringify(shortOne));
  if (shortOne.length){
    const [s, e] = shortOne[0];
    await ev(`video.pause(); D.skipIdle=false; D.skipShort=false; video.currentTime = ${(s+e)/2}; 1`);
    await sleep(300);
    await ev(`video.play(); 1`);
    await sleep(900);
    console.log('[不跳过<5s] 从', ((s+e)/2).toFixed(1), '起播 →', JSON.stringify(await ev(`({t:+video.currentTime.toFixed(2), paused:video.paused})`)));

    await ev(`video.pause(); D.skipIdle=true; D.skipShort=true; video.currentTime = ${(s+e)/2}; 1`);
    await sleep(300);
    await ev(`video.play(); 1`);
    await sleep(1200);
    console.log('[跳过<5s]  从', ((s+e)/2).toFixed(1), '起播 →', JSON.stringify(await ev(`({t:+video.currentTime.toFixed(2), paused:video.paused})`)));
  }
  await ev(`video.pause(); D.skipIdle=false; D.skipShort=false; 1`);
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
