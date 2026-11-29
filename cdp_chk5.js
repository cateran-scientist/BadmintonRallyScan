// 验证本轮 5 项改动：H 开关、时间轴自动跟随、球拍 0.3s、跳过<5s、列表时间 ±1s
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_chk1';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9361', '--user-data-dir=' + UD,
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
      const l = await (await fetch('http://127.0.0.1:9361/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8766'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result);
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(5000);

  console.log('初始:', JSON.stringify(await ev(`({hits: D.mhits.length, auto: D.auto.length,
      man: D.manual.length, dur: D.duration, span: D.span, view0: +D.view0.toFixed(1)})`)));

  // ---- 1. 列表时间 ±1s ----
  console.log('\n[1] 列表时间 vs 标注时间');
  console.log(JSON.stringify(await ev(`(() => {
    const rs = effectiveRallies();
    const a = D.auto.slice().sort((x,y)=>x.start-y.start)[0];
    const hit = rs.find(g => Math.abs(g.end - a.end) < 6 && Math.abs(g.start - a.start) < 6);
    return {raw: [+a.start.toFixed(2), +a.end.toFixed(2)],
            list: hit ? [+hit.start.toFixed(2), +hit.end.toFixed(2)] : null,
            dStart: hit ? +(hit.start - a.start).toFixed(2) : null,
            dEnd: hit ? +(hit.end - a.end).toFixed(2) : null,
            n: rs.length, first: [+rs[0].start.toFixed(2), +rs[0].end.toFixed(2)]};
  })()`)));

  // ---- 2. 跳过<5s ----
  console.log('\n[2] 跳过<5s回合');
  console.log(JSON.stringify(await ev(`(() => {
    const all = effectiveRallies().length;
    D.skipShort = true;
    const few = effectiveRallies().length;
    const hidden = D.hiddenShort;
    renderList();
    const txt = document.getElementById('listCount').textContent;
    const rows = document.querySelectorAll('.item').length;
    D.skipShort = false;
    const back = effectiveRallies().length;
    renderList();
    return {all, few, hidden, back, txt, rows};
  })()`)));

  // ---- 3. H 开关（在 300s，远离已有标记）----
  console.log('\n[3] H 键开关');
  const before = await ev(`D.mhits.length`);
  await ev(`video.currentTime = 300.0; 1`);
  await sleep(400);
  await ev(`document.getElementById('hitBtn').click(); 1`);
  await sleep(400);
  const mid = await ev(`({n: D.mhits.length, has: D.mhits.some(x => Math.abs(x-300)<0.3), txt: document.getElementById('hitInfo').textContent})`);
  await ev(`document.getElementById('hitBtn').click(); 1`);
  await sleep(400);
  const after = await ev(`({n: D.mhits.length, has: D.mhits.some(x => Math.abs(x-300)<0.3)})`);
  console.log('  加之前', before, '加之后', JSON.stringify(mid), '再按一次', JSON.stringify(after));

  // ---- 4. 时间轴自动跟随 ----
  console.log('\n[4] 时间轴自动跟随红线');
  // 4a 正常跟随：视图 0-60，红线到 300 → 应平移
  await ev(`D.span = 60; D.view0 = 0; D.viewAuto = true; video.currentTime = 300; 1`);
  await sleep(700);
  console.log('  seek 到 300 后:', JSON.stringify(await ev(`({t:+video.currentTime.toFixed(1), v0:+D.view0.toFixed(1),
      inView: video.currentTime >= D.view0 && video.currentTime <= D.view0 + D.span, auto: D.viewAuto})`)));
  // 4b 手动平移把红线甩出视口 → 不应自动追
  await ev(`D.viewAuto = false; D.view0 = 0; video.currentTime = 420; 1`);
  await sleep(900);
  console.log('  手动移走后红线在 420、视图 0-60:', JSON.stringify(await ev(`({t:+video.currentTime.toFixed(1),
      v0:+D.view0.toFixed(1), auto: D.viewAuto})`)));
  // 4c 红线回到视口内 → 恢复跟随
  await ev(`video.currentTime = 30; 1`);
  await sleep(700);
  console.log('  红线回到 30（视口内）:', JSON.stringify(await ev(`({v0:+D.view0.toFixed(1), auto: D.viewAuto})`)));
  await ev(`video.currentTime = 200; 1`);
  await sleep(700);
  console.log('  再跑到 200:', JSON.stringify(await ev(`({v0:+D.view0.toFixed(1), auto: D.viewAuto,
      inside: 200 >= D.view0 && 200 <= D.view0 + D.span})`)));

  // ---- 5. 球拍窗口 0.3s ----
  console.log('\n[5] 球拍闪烁窗口');
  console.log(JSON.stringify(await ev(`(() => {
    const h = D.ahits.length ? D.ahits[D.ahits.length-1] : 0;
    return {hit: h,
      at010: lastHitWithin(D.ahits, h + 0.10, 0.30) != null,
      at025: lastHitWithin(D.ahits, h + 0.25, 0.30) != null,
      at031: lastHitWithin(D.ahits, h + 0.31, 0.30) != null,
      at040: lastHitWithin(D.ahits, h + 0.40, 0.30) != null};
  })()`)));

  // 复原视图
  await ev(`D.span = Math.min(D.duration, 600); D.view0 = 0; D.viewAuto = true; video.currentTime = ${before ? 0 : 0}; 1`);
  await sleep(300);
  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/chk_ui.png', Buffer.from(shot.data, 'base64'));
  console.log('\n最终 hits =', await ev(`D.mhits.length`), '（应保持 90）');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
