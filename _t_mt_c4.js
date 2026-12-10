// 第四轮验证：竖拍视频尺寸 / 排版空隙 / 放大镜取样 / 拖线时画面不跳 / 时钟驱动全部视频
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8867;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_c4';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9354',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1010', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map(); const errs = [];
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) return { __err: JSON.stringify(r.exceptionDetails).slice(0, 400) };
  return r.result.value;
};

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9354/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(':' + PORT));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result);
    } else if (m.method === 'Runtime.exceptionThrown') {
      errs.push(m.params.exceptionDetails.text + ' ' + (m.params.exceptionDetails.exception || {}).description);
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(6000);

  // ---------- 0) 打开项目（页面没自动恢复时手动开） ----------
  const boot = await ev(`(async () => {
    if (!D.path){
      const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: 'P:\\\\tracknet\\\\annot.mp4'})});
      applyOpen(await r.json());
      await new Promise(r2 => setTimeout(r2, 4000));
    }
    D.tracks.forEach(t => { t.on = true; });
    D.layoutLock = null;
    seekProject(30);
    await new Promise(r2 => setTimeout(r2, 2000));
    return D.tracks.map(t => (t.name || '') + ' ' + t.w + 'x' + t.h);
  })()`);
  console.log('0) 轨道状态', JSON.stringify(boot));

  // ---------- 1) 尺寸 / 排版 ----------
  const lay = await ev(`(async () => {
    applyLayout();
    await new Promise(r => setTimeout(r, 400));
    const subs = Array.from(document.getElementById('mtracks').children);
    const dims = D.tracks.map((t, i) => trackDims(t, i ? subs[i-1] : video));
    const asp = D.tracks.map(t => +trackAspect(t, phNow()).toFixed(4));
    const els = D.tracks.map((t, i) => (i ? subs[i-1] : video));
    const pics = D.tracks.map((t, i) => {
      const el = els[i];
      const b = el.getBoundingClientRect();
      const ins = (el.style.clipPath || '').match(/[\d.]+/g);
      if (!ins || ins.length < 4) return [Math.round(b.width), Math.round(b.height)];
      const [it, ir, ib, il] = ins.map(Number);
      return [Math.round(b.width - il - ir), Math.round(b.height - it - ib)];
    });
    const cells = (D.layoutCells || []).map(c => c.map(v => Math.round(v)));
    return { area: D.layoutArea, dims, asp, pics, cells, cols: D.layoutCols,
             stage: [document.getElementById('stage').clientWidth, document.getElementById('stage').clientHeight],
             subVW: subs[0] ? [subs[0].videoWidth, subs[0].videoHeight] : null,
             subDisp: subs[0] ? subs[0].style.display : null };
  })()`);
  console.log('1) 排版', JSON.stringify(lay));
  if (lay.cells && lay.cells.length > 1) {
    const [a, b] = lay.cells;
    console.log('   可见区 ' + JSON.stringify(lay.pics) +
      ' 缝隙 ' + (b[0] - (a[0] + a[2])) + 'px, 左白 ' + a[0] + 'px, 右白 ' +
      (lay.area.aw - (b[0] + b[2])) + 'px, 上下 ' + a[1] + '/' +
      (lay.area.ah - (a[1] + a[3])) + 'px');
  }

  // ---------- 2) 时钟：播放 / 暂停 / 倍速 / 越界 ----------
  const p1 = await ev(`(async () => {
    D.tracks.forEach(t => { t.on = true; });
    D.layoutLock = null;
    setRate(1);
    seekProject(30);
    await new Promise(r => setTimeout(r, 400));
    projectPlay();
    await new Promise(r => setTimeout(r, 2000));
    const subs = Array.from(document.getElementById('mtracks').children);
    return { ph: +D.ph.toFixed(2), clk: D.clk.on, vt: +video.currentTime.toFixed(2),
             vpaused: video.paused, subT: subs[0] ? +subs[0].currentTime.toFixed(2) : null,
             subPaused: subs[0] ? subs[0].paused : null,
             label: document.getElementById('vtime').textContent,
             bar: +document.getElementById('seekbar').value };
  })()`);
  console.log('2a) 主区间播放', JSON.stringify(p1));

  const p2 = await ev(`(async () => {
    seekProject(D.duration + 100);
    await new Promise(r => setTimeout(r, 500));
    projectPlay();
    await new Promise(r => setTimeout(r, 1600));
    const subs = Array.from(document.getElementById('mtracks').children);
    return { ph: +D.ph.toFixed(2), clk: D.clk.on, vt: +video.currentTime.toFixed(2),
             vpaused: video.paused, subT: subs[0] ? +subs[0].currentTime.toFixed(2) : null,
             subPaused: subs[0] ? subs[0].paused : null,
             label: document.getElementById('vtime').textContent };
  })()`);
  console.log('2b) 越界播放', JSON.stringify(p2));

  const p3 = await ev(`(async () => {
    projectPause();
    await new Promise(r => setTimeout(r, 500));
    const subs = Array.from(document.getElementById('mtracks').children);
    return { ph: +D.ph.toFixed(2), clk: D.clk.on, vpaused: video.paused,
             subPaused: subs[0] ? subs[0].paused : null,
             icon: document.getElementById('pauseIcon').style.display };
  })()`);
  console.log('2c) 暂停', JSON.stringify(p3));

  const p4 = await ev(`(async () => {
    seekProject(100);
    await new Promise(r => setTimeout(r, 200));
    const a = D.ph; stepInList(1); await new Promise(r => setTimeout(r, 200));
    const b = D.ph; stepInList(-1); await new Promise(r => setTimeout(r, 200));
    const c = D.ph;
    seekProject(D.duration + 50);
    await new Promise(r => setTimeout(r, 200));
    const d0 = D.ph; stepInList(1); await new Promise(r => setTimeout(r, 200));
    return { fwd: +(b - a).toFixed(2), back: +(c - b).toFixed(2),
             outFwd: +(D.ph - d0).toFixed(2), vt: +video.currentTime.toFixed(2) };
  })()`);
  console.log('2d) ±5s 步进', JSON.stringify(p4));

  const p5 = await ev(`(async () => {
    seekProject(40); setRate(2); await new Promise(r => setTimeout(r, 200));
    const a = D.ph; projectPlay(); await new Promise(r => setTimeout(r, 1500));
    const b = D.ph, vt = video.currentTime, pr = video.playbackRate;
    projectPause(); setRate(1);
    return { adv: +(b - a).toFixed(2), rate: pr, vtDelta: +(vt - 40).toFixed(2) };
  })()`);
  console.log('2e) 2× 倍速', JSON.stringify(p5));

  // ---------- 3) 放大镜：取样位置对不对 ----------
  const lou = await ev(`(async () => {
    D.courtTrack = 1;
    D.courtPick = {i: 1, k: Math.max(0, (D.tracks[1].courts || []).length - 1)};
    if (D.courtPick.k >= 0) setCourt(D.tracks[1].courts[D.courtPick.k].court);
    seekProject(30);
    await new Promise(r => setTimeout(r, 1200));
    setCourtEdit(true);
    await new Promise(r => setTimeout(r, 300));
    const src = courtTargetEl();
    const r = mediaRect(src);
    const px = r.left + r.width * 0.30, py = r.top + r.height * 0.40;
    drawLoupe(px, py);
    const lv = document.getElementById('loupeCv');
    const disp = getComputedStyle(lv).display;
    const L = lv.getContext('2d');
    // 放大镜中心偏 10px 处的像素
    const dpr = window.devicePixelRatio || 1;
    const lp = L.getImageData(Math.round((95 + 10) * dpr), Math.round((95 + 10) * dpr), 1, 1).data;
    // 期望：视频里对应位置的像素（vx,vy 偏 10/scale）
    const vw = src.videoWidth, vh = src.videoHeight;
    const sw = Math.max(24, Math.min(vw, vh, vw * 0.025));
    const scale = 190 / sw;
    const vx = 0.30 * vw, vy = 0.40 * vh;
    const sx = Math.max(0, Math.min(vw - sw, vx - sw / 2));
    const sy = Math.max(0, Math.min(vh - sw, vy - sw / 2));
    const c2 = document.createElement('canvas'); c2.width = c2.height = 1;
    const g2 = c2.getContext('2d');
    g2.drawImage(src, sx + 10 / scale, sy + 10 / scale, 1, 1, 0, 0, 1, 1);
    const e = g2.getImageData(0, 0, 1, 1).data;
    // 反证：如果按「元素矩形」而不是「画面矩形」换算，会取到哪
    const rr = src.getBoundingClientRect();
    const badX = (px - rr.left) / rr.width * vw, badY = (py - rr.top) / rr.height * vh;
    setCourtEdit(false);
    return { disp, target: src === video ? 'main' : 'sub',
             targetSize: [rr.width | 0, rr.height | 0], picSize: [r.width | 0, r.height | 0],
             loupeRGB: [lp[0], lp[1], lp[2]], expectRGB: [e[0], e[1], e[2]],
             badPoint: [Math.round(badX), Math.round(badY)], goodPoint: [Math.round(vx), Math.round(vy)] };
  })()`);
  console.log('3) 放大镜', JSON.stringify(lou));

  // ---------- 4) 拖线时画面不跳 ----------
  const jump = await ev(`(async () => {
    D.courtTrack = 1;
    D.courtPick = {i: 1, k: Math.max(0, (D.tracks[1].courts || []).length - 1)};
    if (D.courtPick.k >= 0) setCourt(D.tracks[1].courts[D.courtPick.k].court);
    seekProject(300);
    await new Promise(r => setTimeout(r, 900));
    setCourtEdit(true);
    applyLayout();
    await new Promise(r => setTimeout(r, 300));
    const el = document.getElementById('mtracks').children[0];
    const before = [el.style.left, el.style.top, el.style.width, el.style.height];
    // 模拟拖线：把一条线整体挪一大截，再走编辑时的落盘路径（350ms 后 applyLayout）
    const old = JSON.stringify(courtData.lines[0]);
    courtData.lines[0].p1 = [0.9, 0.2]; courtData.lines[0].p2 = [0.95, 0.25];
    applyLayout();                     // 编辑时的落盘路径也是这个（saveCourtSoon 里调它）
    await new Promise(r => setTimeout(r, 500));
    const during = [el.style.left, el.style.top, el.style.width, el.style.height];
    setCourtEdit(false);
    courtData.lines[0] = JSON.parse(old);
    applyLayout();
    await new Promise(r => setTimeout(r, 300));
    return { before, during, same: JSON.stringify(before) === JSON.stringify(during) };
  })()`);
  console.log('4) 拖线稳定性', JSON.stringify(jump));

  await ev(`(async () => { seekProject(60); await new Promise(r => setTimeout(r, 1200));
    applyLayout(); await new Promise(r => setTimeout(r, 500)); return 1; })()`);
  const shot = await send('Page.captureScreenshot', {format: 'png'});
  require('fs').writeFileSync('sig/mt_c4.png', Buffer.from(shot.data, 'base64'));
  console.log('shot sig/mt_c4.png');
  console.log('errs', errs.length, errs.slice(0, 3));
  await sleep(200);
  chrome.kill();
  process.exit(0);
})().catch(e => { console.error('FAIL', e); process.exit(1); });
