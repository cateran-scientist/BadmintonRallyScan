// 8873 headless Chrome：点第一轨左栏垃圾桶 → 第二轨顺位继承（confirm 自动点「确定」）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8873/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\_t_trm_ui';
const PORT = 9371;
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + PORT,
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1000', URL_], { stdio: 'ignore' });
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
(async () => {
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8873'));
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
  await sleep(7000);
  await ev(`window.__err=[];window.addEventListener('error',e=>window.__err.push(String(e.message)));` +
           `window.confirm=()=>true; seekProject(40); 1`);
  await sleep(800);

  const before = await ev(`JSON.stringify({
    path: D.path, n: D.tracks.length, names: D.tracks.map(t=>t.name),
    offs: D.tracks.map(t=>t.offset),
    man: (D.manEvents||[]).length, autoRaw: (D.autoRaw||[]).length,
    sub: document.getElementById('mtracks').children.length,
    del0: trkCtrlRects(0).del, align0: trkCtrlRects(0).align || null,
    mev: (D.manEvents||[]).map(e=>e.t), ph: D.ph, vt: +(video.currentTime||0).toFixed(2),
    phn: +(phNow()).toFixed(2), dur: +(D.duration||0).toFixed(2)
  })`);
  console.log('BEFORE ' + before);

  // 算出第一轨垃圾桶图标的客户端坐标
  const pt = await ev(`(() => {
    const G = geom(); const r = cv.getBoundingClientRect();
    const R = trkCtrlRects(0); const ln = G.tracks[0];
    return {x: r.left + R.del[0] + R.del[1]/2, y: r.top + ln.y + ln.h/2};
  })()`);
  console.log('CLICK ' + JSON.stringify(pt));
  for (const type of ['mousePressed', 'mouseReleased']) {
    await send('Input.dispatchMouseEvent', { type, x: pt.x, y: pt.y, button: 'left', clickCount: 1 });
    await sleep(60);
  }
  // 等切换（服务端 probe + 页面重装）
  for (let i = 0; i < 24; i++) { await sleep(700); }

  const after = await ev(`JSON.stringify({
    path: D.path, n: D.tracks.length, names: D.tracks.map(t=>t.name),
    offs: D.tracks.map(t=>t.offset),
    man: (D.manEvents||[]).length, mev: (D.manEvents||[]).map(e=>e.t),
    autoRaw: (D.autoRaw||[]).length, ahits: (D.ahits||[]).length,
    sub: document.getElementById('mtracks').children.length,
    vdur: +(video.duration||0).toFixed(2), vsrc: (video.currentSrc||'').slice(0,40),
    ph: D.ph, vt: +(video.currentTime||0).toFixed(2), phn: +(phNow()).toFixed(2),
    projMain: (window.D && document.getElementById('vname').textContent),
    err: window.__err
  })`);
  console.log('AFTER ' + after);

  const j1 = JSON.parse(before), j2 = JSON.parse(after);
  const ok = [];
  const bad = [];
  const chk = (c, msg) => (c ? ok : bad).push(msg);
  chk(/pilot3min/.test(j2.path), 'D.path 换成 pilot3min');
  chk(j2.n === 1 && j2.names[0] === 'pilot3min.mp4', '轨道只剩 1 条且就是 pilot3min');
  chk(Math.abs(j2.offs[0] - 7.0) < 1e-6, '新主轨 offset 仍是 7.0（时间轴不挪）');
  chk(j2.man === j1.man && JSON.stringify(j2.mev) === JSON.stringify(j1.mev), '人标事件跟着过来（时间不变）');
  chk(j2.autoRaw === 0 && j2.ahits === 0, '机标不跟过来（新主视频从头扫）');
  chk(j2.sub === 0, '副轨 <video> 元素已卸掉');
  chk(Math.abs(j2.vdur - 180.03) < 0.5, '主视频换成 pilot3min 的时长 ' + j2.vdur);
  chk((j2.err || []).length === 0, '运行时异常 0');
  chk(Math.abs(j2.phn - 40) < 0.6, '播放头停在原来的时间轴时刻（' + j2.phn + '≈40）');
  chk(Math.abs(j2.vt - (40 - 7)) < 0.8, '新主视频落到对应本地时间（' + j2.vt + '≈33）');
  console.log('PASS ' + ok.length + ' / FAIL ' + bad.length);
  if (bad.length) console.log('FAILED: ' + bad.join(' | '));

  // 服务端回读
  const back = await ev(`(async () => { const r = await (await fetch('/api/state')).json();
    return JSON.stringify({path: r.path, n: r.tracks.length, tracks: r.tracks.map(t=>[t.name,t.offset]),
      man: r.manual.length, auto_hits: r.auto_hits.length, cov: r.coverage.length}); })()`);
  console.log('SERVER ' + back);
  const proj = await ev(`(async () => { const r = await (await fetch('/api/project')).json();
    return JSON.stringify(r); })()`);
  console.log('PROJ ' + proj);
  chrome.kill();
  process.exit(bad.length ? 1 : 0);
})().catch(e => { console.log('ERR ' + e.message); chrome.kill(); process.exit(2); });
