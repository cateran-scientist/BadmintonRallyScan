// 局域网访问验证：用主机名 pc-nuc10:8766 打开，检查页面/视频/数据是否都正常
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const HOST = process.argv[2] || 'pc-nuc10:8766';
const URL_ = 'http://' + HOST + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_lan';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9361', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--no-proxy-server', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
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
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9361/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(HOST.split(':')[0]));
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
  await sleep(6000);

  console.log('location:', await ev('location.href'));
  console.log('page:', JSON.stringify(await ev(`({
    title: document.title,
    path: D.path, name: D.name,
    duration: D.duration,
    manual: D.manual.length, auto: D.auto.length, ahits: D.ahits.length,
    src: (video.currentSrc || '').replace(location.origin, ''),
    readyState: video.readyState, error: video.error ? video.error.code : null,
    canvasW: document.getElementById('cv').width
  })`)));

  // 播 1.2s 看能不能真的解码
  await ev(`video.currentTime = 300; video.play(); 1`);
  await sleep(1600);
  console.log('play:', JSON.stringify(await ev(`({
    t: +video.currentTime.toFixed(2), paused: video.paused,
    readyState: video.readyState, net: video.networkState,
    disp: getComputedStyle(document.getElementById('lives')).flexDirection
  })`)));

  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/lan_page.png', Buffer.from(shot.data, 'base64'));
  console.log('截图 sig/lan_page.png');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
