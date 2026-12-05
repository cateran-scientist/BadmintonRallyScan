// 验证：播放条最右端的全屏按钮（只读页面 + 点一下全屏按钮，不动任何标注）
const { spawn } = require('child_process');
const fs = require('fs');

const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 9345;
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_fs_test';
const SHOT1 = 'P:\\tracknet\\sig\\fs_btn.png';
const SHOT2 = 'P:\\tracknet\\sig\\fs_fullscreen.png';

const chrome = spawn(CHROME, [
  '--headless=new', '--remote-debugging-port=' + PORT, '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', '--disable-gpu', URL_
], { stdio: 'ignore' });

const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(expr) {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 900));
  return r.result.value;
}
async function shot(path, clip) {
  const p = { format: 'png' };
  if (clip) p.clip = Object.assign({ scale: 1 }, clip);
  const s = await send('Page.captureScreenshot', p);
  fs.writeFileSync(path, Buffer.from(s.data, 'base64'));
  return fs.statSync(path).size;
}
async function click(x, y) {
  const base = { x, y, button: 'left', clickCount: 1, buttons: 1 };
  await send('Input.dispatchMouseEvent', Object.assign({ type: 'mousePressed' }, base));
  await sleep(60);
  await send('Input.dispatchMouseEvent', Object.assign({ type: 'mouseReleased' }, base));
}

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('127.0.0.1:8766'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  if (!ws) throw new Error('连不上 Chrome');
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
  };
  await new Promise(r => ws.onopen = r);
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(2500);

  const info = await ev(`(() => {
    const b = document.getElementById('fsBtn');
    if (!b) return {err:'没有 fsBtn'};
    const bar = document.getElementById('videobar');
    const kids = [...bar.children];
    const r = b.getBoundingClientRect();
    const others = kids.filter(k => k !== b).map(k => ({tag:k.tagName, id:k.id, right: Math.round(k.getBoundingClientRect().right)}));
    return {
      isLastChild: kids[kids.length-1] === b,
      idx: kids.indexOf(b), total: kids.length,
      btn: {x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height), right: Math.round(r.right)},
      others,
      barRight: Math.round(bar.getBoundingClientRect().right),
      fsIcon: getComputedStyle(document.getElementById('fsIcon')).display,
      exitIcon: getComputedStyle(document.getElementById('fsExitIcon')).display,
      title: b.title, label: b.getAttribute('aria-label')
    };
  })()`);
  console.log('BEFORE', JSON.stringify(info, null, 1));

  const barBox = await ev(`(() => { const r = document.getElementById('videobar').getBoundingClientRect();
    return {x: Math.max(0, r.x - 10), y: Math.max(0, r.y - 10), width: Math.min(innerWidth, r.width + 20), height: Math.min(innerHeight, r.height + 20)}; })()`);
  console.log('shot1 bytes', await shot(SHOT1, barBox));

  await click(info.btn.x + info.btn.w / 2, info.btn.y + info.btn.h / 2);
  await sleep(900);
  const after = await ev(`(() => ({
    fsElement: document.fullscreenElement ? (document.fullscreenElement.id || document.fullscreenElement.tagName) : null,
    fsIcon: getComputedStyle(document.getElementById('fsIcon')).display,
    exitIcon: getComputedStyle(document.getElementById('fsExitIcon')).display,
    title: document.getElementById('fsBtn').title,
    innerW: innerWidth, innerH: innerHeight
  }))()`);
  console.log('AFTER', JSON.stringify(after));
  console.log('shot2 bytes', await shot(SHOT2));

  const b2 = await ev(`(() => { const r = document.getElementById('fsBtn').getBoundingClientRect(); return {x: r.x + r.width/2, y: r.y + r.height/2}; })()`);
  await click(b2.x, b2.y);
  await sleep(700);
  console.log('AFTER2', JSON.stringify(await ev(`(() => ({fs: document.fullscreenElement ? 'still fullscreen' : 'exited', icon: getComputedStyle(document.getElementById('fsIcon')).display, title: document.getElementById('fsBtn').title}))()`)));

  ws.close(); chrome.kill();
  process.exit(0);
})().catch(e => { console.log('ERR', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
