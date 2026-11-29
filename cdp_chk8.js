// 最后一关：点列表行是否按 ±1s 后的区间播放，且到点自动停
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_chk8';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9364', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9364/json/list')).json();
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
  const errs = [];
  await send('Runtime.enable'); await send('Page.enable');
  ws.addEventListener('message', e => {
    const m = JSON.parse(e.data);
    if (m.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(m.params).slice(0, 200));
  });
  await sleep(5000);

  const rows = await ev(`[...document.querySelectorAll('.item')].slice(0,3).map(el => el.querySelector('.tr').textContent)`);
  console.log('列表前三行:', JSON.stringify(rows));

  console.log('点第 3 行:', JSON.stringify(await ev(`(() => {
    const el = document.querySelectorAll('.item')[2];
    const rs = listSorted();
    const g = rs[2];
    el.click();
    return {row: el.querySelector('.tr').textContent,
            wantStart: +g.start.toFixed(2), wantEnd: +g.end.toFixed(2),
            playTo: D.playTo, key: D.playingKey};
  })()`)));
  await sleep(700);
  console.log('  起播位置:', JSON.stringify(await ev(`({t:+video.currentTime.toFixed(2), paused:video.paused})`)));

  // 直接拖到最后 0.4s 内，看是否会被「跳过回合间」以外的东西打断（skipIdle 关闭）
  await ev(`D.skipIdle = false; video.currentTime = D.playTo - 0.3; 1`);
  await sleep(1200);
  console.log('  播到结尾:', JSON.stringify(await ev(`({t:+video.currentTime.toFixed(2), paused:video.paused, playTo:D.playTo})`)));

  console.log('页面异常:', errs.length ? errs : '无');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
