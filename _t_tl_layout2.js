// 时间轴布局改动验收：频谱高度减半并贴底、3 条 YLP 轨道高度加倍、速度菜单 1fps
// 用法：PORT=8862 venv/Scripts/python.exe _dev_serve_test.py 起服务后 node _t_tl_layout2.js
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_tl_layout2';
const BASE = process.env.BASE || 'http://127.0.0.1:8862';
const CDP_PORT = process.env.CDP_PORT || '9398';
const VIDEO = process.env.VIDEO || 'P:\\tracknet\\annot.mp4';
const OUT = 'P:\\tracknet\\.screenshots\\tl_layout2.png';
let chrome = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
let ok = 0, bad = 0;
const check = (name, cond, extra) => {
  if (cond) { ok++; console.log('  [PASS] ' + name + (extra ? '  ' + extra : '')); }
  else { bad++; console.log('  [FAIL] ' + name + (extra ? '  ' + extra : '')); }
};

(async () => {
  await fetch(BASE + '/api/open', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: VIDEO }) });
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--hide-scrollbars', '--autoplay-policy=no-user-gesture-required',
    '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(BASE.split(':')[2]));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  if (!ws) throw new Error('连不上 Chrome 调试端口');
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = m => {
    const d = JSON.parse(m.data);
    if (d.id && pend.has(d.id)) { const p = pend.get(d.id); pend.delete(d.id);
      d.error ? p.rej(new Error(JSON.stringify(d.error))) : p.res(d.result); }
  };
  await send('Runtime.enable');
  await send('Page.enable');
  const errs = [];
  ws.addEventListener('message', m => {
    const d = JSON.parse(m.data);
    if (d.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(d.params).slice(0, 300));
  });
  await sleep(3500);
  for (let i = 0; i < 60; i++) {
    if (await ev('!!(D.path && D.duration)').catch(() => false)) break;
    await sleep(300);
  }
  await sleep(1200);

  console.log('geom =', await ev('JSON.stringify(geom())'));

  const lay = JSON.parse(await ev(`(() => {
    const G = geom(), cs = getComputedStyle(cv);
    const r = cv.getBoundingClientRect();
    return JSON.stringify({
      px: G.px.map(l => l.h), specH: G.spec.h,
      specBottom: G.spec.y + G.spec.h, axis: G.axis,
      cssH: parseFloat(cs.height), rectH: r.height, H: H,
      man: !!G.man
    });
  })()`));
  console.log('layout =', JSON.stringify(lay));
  check('3 条 YLP 轨道高度=32', lay.px.every(v => v === 32), lay.px.join(','));
  check('声音频谱高度=60（原 120 的一半）', lay.specH === 60, 'h=' + lay.specH);
  check('画布高度 = 轴 + 20（没有大片空白）', Math.abs(lay.cssH - (lay.axis + 20)) <= 1,
    'css=' + lay.cssH + ' axis=' + lay.axis);
  check('频谱底边离画布底只剩刻度行（4px 间距 + 20px 刻度）',
    Math.abs((lay.cssH - lay.specBottom) - 24) <= 1, 'gap=' + (lay.cssH - lay.specBottom));
  check('频谱是最后一条轨道（轴在其下方 4px）', lay.axis === lay.specBottom + 4, 'axis=' + lay.axis);

  // 打开人标轨道：画布要跟着长高，频谱仍然贴底
  await ev('$("manMode").checked = true; $("manMode").dispatchEvent(new Event("change"))');
  await sleep(400);
  const lay2 = JSON.parse(await ev(`(() => {
    const G = geom(), r = cv.getBoundingClientRect();
    return JSON.stringify({ cssH: r.height, specH: G.spec.h, gap: r.height - (G.spec.y + G.spec.h), man: !!G.man });
  })()`));
  console.log('layout(人标) =', JSON.stringify(lay2));
  check('勾人标后频谱仍贴底', lay2.man && Math.abs(lay2.gap - 24) <= 1, 'gap=' + lay2.gap);
  check('勾人标后画布变高（+36）', Math.abs(lay2.cssH - lay.cssH - 36) <= 1,
    lay.cssH + ' → ' + lay2.cssH);
  await ev('$("manMode").checked = false; $("manMode").dispatchEvent(new Event("change"))');
  await sleep(300);

  // 速度菜单里的 1fps
  const hasBtn = await ev(`!!document.querySelector('.speedpop button[data-rate="1fps"]')`);
  check('速度菜单里有 1fps 按钮', !!hasBtn);
  // 先固定到 0：否则会把「服务端恢复上次播放位置」的跳变算进 Δt
  await ev('D.autoSeekTo = null; video.currentTime = 0;');
  await sleep(400);
  const t0 = await ev('video.currentTime');
  await ev(`document.querySelector('.speedpop button[data-rate="1fps"]').click()`);
  await sleep(3200);
  const st = JSON.parse(await ev(`JSON.stringify({
    mode: D.fpsMode, playing: D.fpsPlay, paused: video.paused,
    label: $('speedLabel').textContent,
    on: document.querySelector('.speedpop button[data-rate="1fps"]').classList.contains('on'),
    t: video.currentTime, rate: video.playbackRate
  })`));
  console.log('1fps =', JSON.stringify(st));
  check('进入 1fps 模式', st.mode === true && st.playing === true);
  check('视频元素保持暂停（不按倍速跑）', st.paused === true, 'playbackRate=' + st.rate);
  check('速度标签显示 1fps 且菜单高亮', st.label === '1fps' && st.on === true, st.label);
  // 3.2 秒应当只推进 3 帧左右（1 帧/秒）
  const advanced = st.t - t0;
  check('约每秒推进 1 帧（3.2s 走 3 帧 = 0.1s）', Math.abs(advanced - 0.1) <= 0.045,
    'Δt=' + advanced.toFixed(3));

  // 空格暂停/继续要作用于逐帧定时器
  await ev('togglePlay()');
  await sleep(300);
  const p1 = await ev('D.fpsPlay');
  await ev('togglePlay()');
  await sleep(300);
  const p2 = await ev('D.fpsPlay');
  check('空格可暂停/继续逐帧', p1 === false && p2 === true, p1 + '→' + p2);

  // 选回 0.25× 要退出 1fps
  await ev('setRate(0.25)');
  await sleep(500);
  const st2 = JSON.parse(await ev(`JSON.stringify({ mode: D.fpsMode, rate: video.playbackRate, label: $('speedLabel').textContent })`));
  check('选 0.25× 退出 1fps', st2.mode === false && Math.abs(st2.rate - 0.25) < 1e-3, JSON.stringify(st2));

  check('时间轴/速度改动无 JS 异常', errs.length === 0, errs.join(' | '));

  // 左右键步长：参照 0.25×（5s × 倍速），1fps 下按 1 帧/秒算 = 5 帧
  async function navTest(from){
    await ev(`D.curList = null; video.currentTime = ${from};`);
    await sleep(250);
    const a = await ev('video.currentTime');
    await ev('navStep(1)');
    await sleep(350);
    const b = await ev('video.currentTime');
    return b - a;
  }
  await ev('setRate(0.25)'); await sleep(300);
  const d025 = await navTest(10);
  check('0.25× 左右键一步 = 1.25 s', Math.abs(d025 - 1.25) < 0.06, 'Δ=' + d025.toFixed(3));
  await ev('setRate(1)'); await sleep(300);
  const d1 = await navTest(10);
  check('1× 左右键一步 = 5 s', Math.abs(d1 - 5) < 0.2, 'Δ=' + d1.toFixed(3));
  await ev('setFpsMode(true)'); await sleep(300);
  const dfps = await navTest(10);
  check('1fps 左右键一步 = 5 帧 ≈ 0.167 s', Math.abs(dfps - 5 / 30) < 0.06, 'Δ=' + dfps.toFixed(3));

  // 截图：时间轴区域 + 速度菜单
  await ev('setFpsMode(true)');
  await sleep(600);
  const box = JSON.parse(await ev(`(() => { const r = $('tlbox').getBoundingClientRect();
    return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height}); })()`));
  const shot = await send('Page.captureScreenshot', { format: 'png',
    clip: { x: Math.round(box.x), y: Math.round(box.y), width: Math.round(box.width), height: Math.round(box.height), scale: 1 } });
  fs.writeFileSync(OUT, Buffer.from(shot.data, 'base64'));
  console.log('截图 →', OUT);
  console.log('\n结果: ' + ok + ' 通过 / ' + bad + ' 失败');
  ws.close(); chrome.kill();
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error('ERROR', e.message); if (chrome) chrome.kill(); process.exit(1); });
