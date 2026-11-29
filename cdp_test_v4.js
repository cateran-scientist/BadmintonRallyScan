// 验证：两个"比赛中"标签分开显示 + 检测跟随/绕回
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_shot2';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9341', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9341/json/list')).json();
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
  await sleep(3500);

  // 1) 两个标签：580s 处人工与自动重叠，应同时显示
  const both = await ev(`(async () => {
    const v = document.getElementById('v');
    await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = 580; });
    await new Promise(r => setTimeout(r, 400));
    updateLive();
    return {man: getComputedStyle(document.getElementById('liveMan')).display,
            auto: getComputedStyle(document.getElementById('liveAuto')).display,
            manual: !!manualAt(580), autoR: !!rallyAt(580),
            rects: [document.getElementById('liveMan').getBoundingClientRect(),
                    document.getElementById('liveAuto').getBoundingClientRect()]};
  })()`);
  console.log('两者重叠时:', JSON.stringify(both));

  // 2) 仅在人工回合内（如 560s 之前找一个人工有、自动没有的点）
  const onlyMan = await ev(`(async () => {
    const v = document.getElementById('v');
    let t = null;
    for (const [a,b] of D.manual){ if (!D.auto.some(g => g.start-0.2 < b && g.end+0.2 > a)) { t = (a+b)/2; break; } }
    if (t === null) return {none:true};
    await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = t; });
    await new Promise(r => setTimeout(r, 400));
    updateLive();
    return {t: +t.toFixed(2), man: getComputedStyle(document.getElementById('liveMan')).display,
            auto: getComputedStyle(document.getElementById('liveAuto')).display};
  })()`);
  console.log('仅人工:', JSON.stringify(onlyMan));

  // 3) 检测跟随：从 500s 开始，采样 currentTime
  await ev(`(async () => {
    const v = document.getElementById('v');
    await new Promise(r => { v.addEventListener('seeked', r, {once:true}); v.currentTime = 500; });
    document.getElementById('detectBtn').click();
    return true;
  })()`);
  const samples = [];
  for (let i = 0; i < 10; i++) {
    await sleep(2500);
    const s = await ev(`({t: +document.getElementById('v').currentTime.toFixed(1),
                          proc: D.det ? D.det.processed : null,
                          pass: D.det ? D.det.pass_i : null,
                          run: D.det ? D.det.running : null,
                          n: D.auto.length, live: document.getElementById('liveAuto').style.display})`);
    samples.push(s);
    console.log('  ', JSON.stringify(s));
    if (!s.run) break;
  }
  const wrapped = samples.some(s => s.pass === 1);
  console.log('绕回开头:', wrapped);
  await send('Page.captureScreenshot', {}).then(r => {
    require('fs').writeFileSync('sig/app_v5.png', Buffer.from(r.data, 'base64'));
  });
  chrome.kill();
  process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
