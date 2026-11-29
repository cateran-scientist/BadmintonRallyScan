// 验证：跳过回合间（选真正的空档）/ 使用人工标注的合并结果 / 三条击球轨道截图
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_skip';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9355', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9355/json/list')).json();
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

  // 真正的空档：相邻两回合间隔 > 15s
  const plan = await ev(`(() => { const rs = effectiveRallies();
      for (let i = 0; i + 1 < rs.length; i++){
        const gap = rs[i+1].start - rs[i].end;
        if (gap > 15) return {from: +(rs[i].end + 4).toFixed(2), next: +rs[i+1].start.toFixed(2), gap: +gap.toFixed(1)};
      } return null; })()`);
  console.log('空档:', JSON.stringify(plan));

  await ev(`(async () => { const c = document.getElementById('skipIdle'); c.checked = true; c.onchange({target:c});
      D.playTo = null; video.currentTime = ${plan.from}; await video.play().catch(()=>{}); return 1; })()`);
  await sleep(1600);
  const j1 = await ev(`+video.currentTime.toFixed(2)`);
  await sleep(1200);
  const j2 = await ev(`+video.currentTime.toFixed(2)`);
  console.log('跳过回合间:', plan.from, '→', j1, '(目标', plan.next + ')', '再 1.2s:', j2);

  // 使用人工标注
  await ev(`(() => { video.pause(); const c = document.getElementById('skipIdle'); c.checked = false; c.onchange({target:c});
      const u = document.getElementById('useManual'); u.checked = true; u.onchange({target:u}); return 1; })()`);
  await sleep(500);
  const eff = await ev(`(() => { const rs = effectiveRallies();
      const man = rs.filter(g => g.src === 'manual'), auto = rs.filter(g => g.src === 'auto');
      const clash = auto.filter(g => man.some(m => Math.min(m.end, g.end) - Math.max(m.start, g.start) > 0.12));
      return {total: rs.length, man: man.length, auto: auto.length, clash: clash.length,
              first: rs.slice(0, 5).map(g => [g.start.toFixed(1), g.end.toFixed(1), g.src])};
    })()`);
  console.log('使用人工标注:', JSON.stringify(eff),
    '列表行数', await ev(`document.querySelectorAll('.item').length`),
    '人工徽章', await ev(`document.querySelectorAll('.item .badge').length`));

  // 截图：三条击球轨道（放大 60-90s，朋友击球很密）
  await ev(`(async () => { const u = document.getElementById('useManual'); u.checked = false; u.onchange({target:u});
      D.view0 = 60; D.span = 30; fitCanvas(); draw(); return 1; })()`);
  await sleep(400);
  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/new_lanes.png', Buffer.from(shot.data, 'base64'));
  console.log('截图 sig/new_lanes.png');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
