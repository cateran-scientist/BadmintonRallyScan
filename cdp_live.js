// 精确检查两个标签的可见性与几何位置
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_live';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9342', '--user-data-dir=' + UD,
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
const PROBE = `(t) => {
  const R = el => { const b = el.getBoundingClientRect(); return {x:Math.round(b.x),y:Math.round(b.y),w:Math.round(b.width),h:Math.round(b.height)}; };
  const man = document.getElementById('liveMan'), au = document.getElementById('liveAuto'), box = document.getElementById('lives');
  const cs = el => getComputedStyle(el);
  return {
    t: +document.getElementById('v').currentTime.toFixed(2),
    manOn: !!manualAt(t), autoOn: !!rallyAt(t),
    man: {disp: cs(man).display, vis: cs(man).visibility, op: cs(man).opacity, rect: R(man)},
    auto: {disp: cs(au).display, vis: cs(au).visibility, op: cs(au).opacity, rect: R(au)},
    box: {disp: cs(box).display, z: cs(box).zIndex, rect: R(box)},
    stage: R(document.getElementById('stage')),
    video: R(document.getElementById('v')),
    atCenter: (() => { const r = R(box); const e = document.elementFromPoint(r.x + r.w/2, r.y + r.h/2); return e ? e.id + '.' + e.tagName : null; })()
  };
}`;
async function probe(t) {
  return await ev(`(async () => {
    const v = document.getElementById('v');
    await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = ${t}; });
    await new Promise(r => setTimeout(r, 500));
    updateLive();
    return (${PROBE})(${t});
  })()`);
}
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9342/json/list')).json();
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

  console.log('--- 68.5s（人工+自动都有）---');
  console.log(JSON.stringify(await probe(68.5), null, 1));
  console.log('--- 580s（人工+自动都有，长回合）---');
  console.log(JSON.stringify(await probe(580), null, 1));
  console.log('--- 44s（都没有）---');
  console.log(JSON.stringify((await probe(44)).man.disp + ' / ' + (await probe(44)).auto.disp));

  // 截图：580s 时两个标签并排
  await probe(580);
  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/app_labels.png', Buffer.from(shot.data, 'base64'));
  chrome.kill();
  process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
