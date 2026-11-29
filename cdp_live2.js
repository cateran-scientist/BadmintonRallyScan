// 自动检测进行中：截图确认两个标签同时出现且不重叠
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_live2';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9343', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(e) {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
}
const ST = `({
  t: +document.getElementById('v').currentTime.toFixed(1),
  proc: D.det ? +D.det.processed.toFixed(1) : null,
  pass: D.det ? D.det.pass_i : null,
  run: D.det ? D.det.running : null,
  manOn: !!manualAt(document.getElementById('v').currentTime),
  autoOn: !!rallyAt(document.getElementById('v').currentTime),
  manD: document.getElementById('liveMan').style.display || 'css',
  autoD: document.getElementById('liveAuto').style.display || 'css',
  manX: Math.round(document.getElementById('liveMan').getBoundingClientRect().x),
  manW: Math.round(document.getElementById('liveMan').getBoundingClientRect().width),
  autoX: Math.round(document.getElementById('liveAuto').getBoundingClientRect().x),
  autoW: Math.round(document.getElementById('liveAuto').getBoundingClientRect().width)
})`;
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9343/json/list')).json();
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
  await sleep(4000);

  await ev(`(async () => {
    const v = document.getElementById('v');
    await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = 56; });
    await new Promise(r => setTimeout(r, 300));
    document.getElementById('detectBtn').click();
    return true;
  })()`);

  let shotDone = false;
  for (let i = 0; i < 22; i++) {
    await sleep(1200);
    const s = await ev(ST);
    console.log(JSON.stringify(s));
    if (!shotDone && s.autoOn && s.manOn) {
      const shot = await send('Page.captureScreenshot', {});
      require('fs').writeFileSync('sig/app_both.png', Buffer.from(shot.data, 'base64'));
      shotDone = true;
      console.log('  >> 截图已保存 sig/app_both.png');
      break;
    }
  }
  if (!shotDone) console.log('未抓到同时出现的时刻');
  await ev(`fetch('/api/detect/stop',{method:'POST'}).catch(()=>0)`);
  chrome.kill();
  process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
