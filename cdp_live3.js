// 验证：视频上叠加的两行标签（红=人工小人 / 橙=自动机器人）+ 击球瞬间球拍闪烁
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_live3';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9353', '--user-data-dir=' + UD,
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
const probe = `(() => {
  const g = id => { const el = document.getElementById(id); const r = el.getBoundingClientRect();
    return {id, disp: getComputedStyle(el).display, x: Math.round(r.x), y: Math.round(r.y),
            w: Math.round(r.width), h: Math.round(r.height),
            cls: el.className, bg: getComputedStyle(el).backgroundColor}; };
  const rk = id => { const el = document.getElementById(id); const r = el.getBoundingClientRect();
    return {id, op: +getComputedStyle(el).opacity, x: Math.round(r.x), y: Math.round(r.y),
            w: Math.round(r.width), show: el.classList.contains('show')}; };
  return {t: +video.currentTime.toFixed(2), man: g('liveMan'), auto: g('liveAuto'),
          mr: rk('manRacket'), ar: rk('autoRacket')};
})()`;

(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9353/json/list')).json();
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

  // 造一个 580s 附近「人工 + 自动」同时成立的场景（只改内存，不写服务端）
  const setup = await ev(`(() => {
    D.auto = D.auto.filter(g => !(g.start >= 570 && g.start <= 590));
    D.auto.push({start: 578.0, end: 586.0, duration: 8, motion: 0.04, intensity: 1.0, score: 3.0, hits: 4});
    D.auto.sort((a, b) => a.start - b.start);
    D.mhits = [580.40];
    D.ahits = [580.55];
    video.pause();
    video.currentTime = 580.62;
    return {manual: D.manual.filter(x => x[0] < 581 && x[1] > 580).length, auto: D.auto.length};
  })()`);
  console.log('注入:', JSON.stringify(setup));
  await sleep(900);
  console.log('击球窗口内:', JSON.stringify(await ev(probe), null, 0));
  let shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/live_rows.png', Buffer.from(shot.data, 'base64'));

  // 拖到窗口外（>0.52s 之后）→ 球拍应消失、标签仍在
  await ev(`video.currentTime = 583.20; 1`);
  await sleep(700);
  console.log('窗口外:', JSON.stringify(await ev(probe)));
  shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/live_rows2.png', Buffer.from(shot.data, 'base64'));

  // 不在回合内 → 两行都隐藏
  await ev(`D.auto = D.auto.filter(g => !(g.start >= 570 && g.start <= 590)); D.manual = D.manual.filter(x => !(x[0] < 583.2 && x[1] > 583.2)); video.currentTime = 583.2; updateLive(); 1`);
  await sleep(500);
  console.log('回合外:', JSON.stringify(await ev(probe)));

  console.log('截图 sig/live_rows.png / sig/live_rows2.png');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
