// 验证「新追踪号登场闪电」：首帧满不透明、1 秒内淡出、严格在框内、1 秒后不再出现
// 只跑隔离端口 8866（app_state.test.json），不碰 8766 / 用户项目文件
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_bolt';
const BASE = 'http://127.0.0.1:8866';
const CDP_PORT = '9393';
let chrome = null, ws = null, id = 0;
const pend = new Map();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
};
let bad = 0;
const check = (n, c, x) => { console.log((c ? '  [PASS] ' : '  [FAIL] ') + n + (x === undefined ? '' : '  → ' + x)); if (!c) bad++; };

// 框内黄色统计（判据两档：满不透明严、半透明宽）
const probeJS = (b, loose) => `(() => {
  const b = ${JSON.stringify(b)};
  const w = dbgCv.clientWidth, h = dbgCv.clientHeight;
  const d = dbgCtx.getImageData(0, 0, dbgCv.width, dbgCv.height).data;
  const W = dbgCv.width, H = dbgCv.height, sx = W / Math.max(1, w), sy = H / Math.max(1, h);
  const x1 = b[0]*w, y1 = b[1]*h, x2 = b[2]*w, y2 = b[3]*h;
  let n = 0, mnx = 1e9, mxx = -1e9, mny = 1e9, mxy = -1e9;
  for (let py = Math.max(0, Math.floor(y1*sy)); py < Math.min(H, Math.ceil(y2*sy)); py++){
    for (let px = Math.max(0, Math.floor(x1*sx)); px < Math.min(W, Math.ceil(x2*sx)); px++){
      const i = (py*W + px)*4;
      const r = d[i], g = d[i+1], bb = d[i+2], a = d[i+3];
      const ok = ${loose ? '(r > 150 && g > 125 && bb < 135 && (r-bb) > 65)'
                         : '(r > 205 && g > 150 && bb < 120 && (r-bb) > 100)'};
      if (a > 60 && ok){
        n++; if (px<mnx)mnx=px; if (px>mxx)mxx=px; if (py<mny)mny=py; if (py>mxy)mxy=py;
      }
    }
  }
  const bw = Math.max(1,(x2-x1)*sx), bh = Math.max(1,(y2-y1)*sy);
  return JSON.stringify({n, area:n/(bw*bh), spanX: n ? (mxx-mnx+1)/bw : 0, spanY: n ? (mxy-mny+1)/bh : 0});
})()`;

(async () => {
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--autoplay-policy=no-user-gesture-required',
    '--hide-scrollbars', '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  let page = null;
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
      page = l.find(t => t.type === 'page' && t.url.includes('8866'));
      if (page) break;
    } catch (e) {}
    await sleep(300);
  }
  if (!page) throw new Error('连不上 Chrome 调试端口');
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
  };
  const errs = [];
  await send('Runtime.enable'); await send('Page.enable');
  ws.addEventListener('message', e => {
    const m = JSON.parse(e.data);
    if (m.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(m.params).slice(0, 300));
  });

  await sleep(2500);
  for (let i = 0; i < 60; i++) {
    if (await ev('typeof D !== "undefined" && typeof applyOpen === "function"')) break;
    await sleep(300);
  }
  // 测试 state 里没有项目键，页面启动后是「没有项目」的空壳：显式打开基准视频
  await ev(`(async () => {
    const info = await (await fetch('/api/open', {method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})})).json();
    if (!info.cancelled){ applyOpen(info); setProject(null); }
    return JSON.stringify({cancelled: !!info.cancelled, err: info.error || ''});
  })()`);
  for (let i = 0; i < 80; i++) {
    if (await ev('!!D.path && video.readyState >= 2')) break;
    await sleep(300);
  }
  const st0 = await ev('JSON.stringify({path:D.path, rs:video.readyState, w:video.videoWidth, dur:video.duration})');
  console.log('首屏：' + st0);
  check('视频已载入', /annot\.mp4/.test(st0));

  // 只开 640+256 这一条人形框轨道
  await ev(`DBG.pose = [false,true]; saveDbg(); ensurePoseExp(); applyPeopleAlgo(); 1`);
  let ready = false;
  for (let i = 0; i < 60; i++) {
    ready = await ev(`!!(D.pexp && D.pexp.people && D.pexp.people.ylp640_256 && D.pexp.people.ylp640_256.length)`);
    if (ready) break;
    await sleep(400);
  }
  check('人形 640+256 数据载入', ready);
  if (!ready) throw new Error('人形 640+256 数据没载入，后面测不了');
  await sleep(800);

  // 各号第一次出现的时刻（页面里同一个函数算的，和绘制用的是同一份缓存）
  const t0s = JSON.parse(await ev(`(() => {
    const tr = ensureVariantTracks('ylp640_256');
    const m = trackFirstSeen(tr);
    const out = [];
    for (const [k, t] of m) if (t > 4 && t < 120) out.push([+k, +t]);
    out.sort((a,b) => a[1]-b[1]);
    return JSON.stringify(out.slice(0, 8));
  })()`));
  console.log('候选号（号, 首次出现秒）：' + JSON.stringify(t0s));
  check('能算出每个号的首次出现时刻', t0s.length > 0, t0s.length + ' 个');
  if (!t0s.length) throw new Error('没有可用候选号');
  const [idPick, t0] = t0s[0];

  // 某一时刻该号的框（归一化）；号不在这一帧就返回 null
  const boxAt = async t => JSON.parse(await ev(`(() => {
    const tr = ensureVariantTracks('ylp640_256');
    const ti = rowIndexAt(tr.tracks, ${t});
    if (ti < 0) return JSON.stringify(null);
    const e = (tr.tracks[ti][1] || []).find(q => q[0] === ${idPick});
    return JSON.stringify(e ? e[4].bbox : null);
  })()`));

  const seek = async t => {
    await ev(`new Promise(res => { const f = () => res(1);
      video.addEventListener('seeked', f, {once:true}); video.currentTime = ${t};
      setTimeout(() => { video.removeEventListener('seeked', f); res(0); }, 3000); })`);
    await sleep(450);
    await ev('drawDbgOverlay(); 1');
    await sleep(120);
  };

  // 1) 首帧：满不透明，闪电应该撑满框线内侧
  const b0 = await boxAt(t0);
  check('该号首帧有检测框', !!b0, JSON.stringify(b0));
  if (!b0) throw new Error('首帧没框');
  await seek(t0);
  const p1 = JSON.parse(await ev(probeJS(b0, false)));
  console.log('选中 #' + idPick + ' @ ' + t0.toFixed(3) + ' s，框 = ' + JSON.stringify(b0));
  console.log('首帧：' + JSON.stringify(p1));
  check('首帧出现闪电', p1.n > 300 || p1.area > 0.12, '像素 ' + p1.n + '，占框 ' + (p1.area*100).toFixed(1) + '%');
  check('闪电横向撑到框线内沿', p1.spanX > 0.60, (p1.spanX*100).toFixed(0) + '%');
  check('闪电纵向撑到框线内沿', p1.spanY > 0.60, (p1.spanY*100).toFixed(0) + '%');

  // 2) 严格框内：框左右外 2~7 px 的竖带里不该有任何闪电黄（编号在上下，走不到左右带）
  const outsideN = await ev(`(() => {
    const b = ${JSON.stringify(b0)};
    const w = dbgCv.clientWidth, h = dbgCv.clientHeight;
    const d = dbgCtx.getImageData(0, 0, dbgCv.width, dbgCv.height).data;
    const W = dbgCv.width, H = dbgCv.height, sx = W/w, sy = H/h;
    const x1 = b[0]*w*sx, x2 = b[2]*w*sx, y1 = b[1]*h*sy, y2 = b[3]*h*sy;
    let n = 0;
    const hit = (px, py) => {
      if (px < 0 || py < 0 || px >= W || py >= H) return 0;
      const i = (Math.floor(py)*W + Math.floor(px))*4;
      const r = d[i], g = d[i+1], bb = d[i+2], a = d[i+3];
      return (a > 60 && r > 205 && g > 150 && bb < 120 && (r-bb) > 100) ? 1 : 0;
    };
    for (let py = y1; py <= y2; py++)
      for (let dx = 2*sx; dx <= 7*sx; dx++){ n += hit(x1-dx, py); n += hit(x2+dx, py); }
    return n;
  })()`);
  check('闪电严格在框内（左右框外 2~7 px 无黄色）', outsideN === 0, outsideN);

  // 3) 0.5 s：闪电还在但明显变淡（用该时刻自己的框统计，别拿首帧的框）
  const tMid = t0 + 0.5;
  const bMid = await boxAt(tMid);
  await seek(tMid);
  const nMid = bMid ? JSON.parse(await ev(probeJS(bMid, true))).n : 0;
  console.log('0.5 s（这一帧' + (bMid ? '有' : '没') + '框）：闪电黄像素 ' + nMid + '（首帧 ' + p1.n + '）');
  check('0.5 s 时闪电还在（半透明，未提前消失）', nMid > 20, nMid);

  // 4) 1 秒后：不应再有闪电
  const tAfter = t0 + 1.6;
  const bAfter = await boxAt(tAfter);
  await seek(tAfter);
  const p3 = bAfter ? JSON.parse(await ev(probeJS(bAfter, true))) : {n: 0};
  console.log('1.6 s：闪电黄像素 ' + p3.n);
  check('1.6 s 后闪电已完全消失', p3.n < 12, p3.n + ' vs 首帧 ' + p1.n);

  // 5) 中间段不误闪：拖到该号末帧
  const tEnd = await ev(`(() => { const tr = ensureVariantTracks('ylp640_256');
    const rows = tr.tracks.filter(r => (r[1]||[]).some(e => e[0] === ${idPick}));
    return rows.length ? rows[rows.length-1][0] : -1; })()`);
  if (tEnd > t0 + 3) {
    const bEnd = await boxAt(tEnd);
    await seek(tEnd);
    const n4 = bEnd ? JSON.parse(await ev(probeJS(bEnd, true))).n : 0;
    console.log('该号末帧（' + (+tEnd).toFixed(2) + ' s）闪电黄像素 ' + n4);
    check('轨迹中后段不误闪', n4 < 12, n4);
  }

  console.log('页面异常：' + (errs.length ? errs.join(' | ') : '无'));
  check('无 JS 运行异常', errs.length === 0);
  console.log(bad ? ('\n失败 ' + bad + ' 项') : '\n全部通过');
  ws.close(); chrome.kill();
  setTimeout(() => process.exit(bad ? 1 : 0), 300);
})().catch(e => { console.error('测试异常：' + e.message); try { chrome && chrome.kill(); } catch (_) {}
  process.exit(2); });
