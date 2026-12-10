// 验证：删轨确认 / 项目时钟（独立时间基）/ 第二轨放大镜 / 大场地图标
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8867;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_clk';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9351',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map(); const errs = [];
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) return { __err: JSON.stringify(r.exceptionDetails).slice(0, 300) };
  return r.result.value;
};
async function clickCanvas(x, y, button) {
  const rect = await ev(`(function(){ const r=document.getElementById('cv').getBoundingClientRect();
    return [r.left, r.top]; })()`);
  const cx = rect[0] + x, cy = rect[1] + y;
  const b = button || 'left';
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: b, clickCount: 1, buttons: b === 'left' ? 1 : 2 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: cx, y: cy, button: b, clickCount: 1, buttons: 0 });
  await sleep(320);
}

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9351/json/list')).json();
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
  await sleep(5500);
  const open = await ev(`(async () => {
    if (!D.path){
      const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: 'P:\\\\tracknet\\\\annot.mp4'})});
      applyOpen(await r.json());
      await new Promise(r2 => setTimeout(r2, 3500));
    }
    return {tracks: D.tracks.length, names: D.tracks.map(t => t.name),
            durs: D.tracks.map(t => Math.round(t.dur)), courts: D.tracks.map(t => (t.courts||[]).length),
            rng: tlRange().map(v => Math.round(v)), dur: Math.round(D.duration)};
  })()`);
  console.log('0) 打开', JSON.stringify(open));

  // ---- 1) 删轨确认：confirm 返回 false 应不删，true 才删 ----
  const c1 = await ev(`(async () => {
    const n0 = D.tracks.length;
    const payload = D.tracks.map(t => ({path:t.path, name:t.name, offset:t.offset, on:t.on,
      muted:t.muted, dur:t.dur, w:t.w, h:t.h, aud:t.aud, courts:t.courts}));
    const old = window.confirm; window.confirm = () => false;
    trackRemove(1);
    const n1 = D.tracks.length;
    window.confirm = () => true;
    trackRemove(D.tracks.length - 1);           // 删最后一条（不动用户的主副轨关系）
    const n2 = D.tracks.length;
    window.confirm = old;
    await new Promise(r => setTimeout(r, 500));   // 等 trackRemove 排队的 saveTracksSoon 落盘
    // 复原（服务端 + 前端），别把测试状态写脏
    await fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: D.path, tracks: payload})});
    const j = await (await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: D.path})})).json();
    applyOpen(j);
    await new Promise(r => setTimeout(r, 1500));
    return {n0, n1, n2, cancelKept: n0 === n1, okDeleted: n2 === n0 - 1, restored: D.tracks.length};
  })()`);
  console.log('1) 删轨确认', JSON.stringify(c1));

  // ---- 2) 项目时钟：播放头在主视频之外，按播放应接管并推进 ----
  const ck = await ev(`(async () => {
    D.tracks.forEach(t => { t.on = true; });
    const t1 = D.tracks[1];
    const pre = {ph: D.ph, vt: +video.currentTime.toFixed(2)};
    seekProject(Math.min(t1.offset + 1200, t1.offset + t1.dur - 5));   // 远在主视频之后
    await new Promise(r => setTimeout(r, 300));
    const p0 = D.ph;
    togglePlay();                                  // 主视频没内容 → 应走项目时钟
    await new Promise(r => setTimeout(r, 1600));
    const p1 = D.ph;
    const el = document.getElementById('mtracks').children[0];
    const mid = {on: D.clk.on, ph0: +p0.toFixed(2), ph1: +p1.toFixed(2),
                 adv: +(p1 - p0).toFixed(2), vPaused: video.paused,
                 subPaused: el ? el.paused : null, subT: el ? +el.currentTime.toFixed(2) : null,
                 playing: projectPlaying(), btnIcon: document.getElementById('playIcon').style.display};
    await new Promise(r => setTimeout(r, 1200));
    mid.subT2 = el ? +el.currentTime.toFixed(2) : null;
    mid.ph2 = +D.ph.toFixed(2);
    togglePlay();                                  // 暂停
    mid.afterPause = {on: D.clk.on, ph: +D.ph.toFixed(2), subPaused: el ? el.paused : null,
                      playing: projectPlaying()};
    return {pre, mid};
  })()`);
  console.log('2) 项目时钟接管', JSON.stringify(ck));

  // ---- 3) 时钟是否会自动把播放交还给主视频 ----
  const hand = await ev(`(async () => {
    D.tracks.forEach(t => { t.on = true; });
    seekProject(mainLo() + 1e6 > 1e5 ? Math.min(tlRange()[1] - 4, mainHi() + 30) : 30);
    await new Promise(r => setTimeout(r, 300));
    togglePlay();                                  // 进时钟
    const a = {on: D.clk.on, ph: +D.ph.toFixed(2)};
    seekProject(60);                               // 拖回主视频区间（时钟仍开着，tick 里应交接）
    await new Promise(r => setTimeout(r, 1200));
    const b = {on: D.clk.on, ph: +D.ph.toFixed(2), vPaused: video.paused,
               vt: +video.currentTime.toFixed(2), playing: projectPlaying()};
    projectPause();
    return {a, b};
  })()`);
  console.log('3) 时钟→主视频交接', JSON.stringify(hand));

  // ---- 3b) 主视频播完自动接续到副机位 ----
  const endc = await ev(`(async () => {
    D.tracks.forEach(t => { t.on = true; });
    const oldSkip = D.skipIdle; D.skipIdle = false;
    seekProject(mainHi() - 2.5);
    await new Promise(r => setTimeout(r, 400));
    togglePlay();
    await new Promise(r => setTimeout(r, 4200));
    const el = document.getElementById('mtracks').children[0];
    const o = {on: D.clk.on, ph: +D.ph.toFixed(2), hi: +mainHi().toFixed(2),
               vPaused: video.paused, vt: +video.currentTime.toFixed(2),
               sub: el ? {p: el.paused, t: +el.currentTime.toFixed(2)} : null};
    projectPause();
    D.skipIdle = oldSkip;
    return o;
  })()`);
  console.log('3b) 播完自动接续', JSON.stringify(endc));

  // ---- 4) 第二轨放大镜 ----
  const lou = await ev(`(async () => {
    const i = 1, tr = D.tracks[i];
    // 用户的第二轨目前没有标定：临时把主轨那套复制一份给第二轨（只在这个隔离状态里）
    if (!tr.courts || !tr.courts.length){
      const c0 = (D.tracks[0].courts || [])[0];
      if (!c0 || !c0.court) return {skip: 'no main court'};
      tr.courts = [{t: 1, court: JSON.parse(JSON.stringify(c0.court))}];
    }
    D.tracks.forEach(t => { t.on = true; });
    D.layoutLock = null;
    seekProject((+tr.offset) + tr.courts[0].t + 1);
    await new Promise(r => setTimeout(r, 800));
    D.courtTrack = i; useCourtPick(i, 0); setCourtEdit(true);
    await new Promise(r => setTimeout(r, 600));
    const el = document.getElementById('mtracks').children[i-1];
    el.preload = 'auto';
    try { el.currentTime = Math.max(0, D.ph - (+tr.offset)); } catch(_) {}
    await new Promise(r => setTimeout(r, 1200));
    return {rs: el.readyState, vw: el.videoWidth, rect: (function(){
      const a = el.getBoundingClientRect(); return [Math.round(a.left), Math.round(a.top), Math.round(a.width), Math.round(a.height)];})()};
  })()`);
  console.log('4a) 第二轨就绪', JSON.stringify(lou));
  const rect = lou && lou.rect;
  if (rect && rect[2] > 0) {
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: rect[0] + rect[2] / 2, y: rect[1] + rect[3] / 2, buttons: 0 });
    await sleep(500);
  }
  const lou2 = await ev(`(function(){
    const c = document.getElementById('loupeCv');
    let mean = 0;
    try {
      const g = c.getContext('2d'); const d = g.getImageData(0, 0, c.width, c.height).data;
      let s = 0; for (let i = 0; i < d.length; i += 4) s += d[i] + d[i+1] + d[i+2];
      mean = Math.round(s / (d.length / 4) / 3);
    } catch(e) { mean = -1; }
    return {disp: c.style.display, w: c.width, h: c.height, mean, target: (function(){
      const t = courtTargetEl(); return t === video ? 'main' : 'sub'; })()};
  })()`);
  console.log('4b) 放大镜', JSON.stringify(lou2));

  // ---- 5) 左键点大旗子：应弹「编辑 / 删除」菜单，且不该拖动轨道 ----
  const flag = await ev(`(async () => {
    setCourtEdit(false);
    const tr = D.tracks[1];
    if (!(tr.courts || []).length) return {skip: 1};
    D.view0 = Math.max(0, (+tr.offset) - 2); D.span = 40; D.spanFull = false; clampView(); draw();
    await new Promise(r => setTimeout(r, 250));
    const ln = (geom().tracks || []).find(l => l.i === 1);
    return {x: Math.round(xT((+tr.offset) + tr.courts[0].t)), y: ln.y + ln.h - 10,
            off0: +tr.offset};
  })()`);
  if (flag && flag.x) {
    await clickCanvas(flag.x + 8, flag.y);
    const m = await ev(`({disp: document.getElementById('menu').style.display,
      items: Array.from(document.querySelectorAll('#menu div')).map(d => d.textContent).filter(Boolean),
      off: +D.tracks[1].offset})`);
    console.log('5) 左键点旗子', JSON.stringify(m), 'offset 未变:', m.off === flag.off0);
    await ev(`menu.style.display='none'`);
  } else console.log('5) 左键点旗子 跳过', JSON.stringify(flag));

  // ---- 5b) 轨道底部绿带是否真的画出来了（采样画布像素） ----
  const band = await ev(`(function(){
    const G = geom(); const ln = (G.tracks || []).find(l => l.i === 1);
    if (!ln) return {skip: 1};
    const cv2 = document.getElementById('cv');
    const dpr = cv2.width / cv2.clientWidth;
    const g = cv2.getContext('2d');
    const pick = yy => { const d = g.getImageData(Math.round(260 * dpr), Math.round(yy * dpr), 1, 1).data;
                         return [d[0], d[1], d[2]]; };
    return {h: ln.h, bottom: pick(ln.y + ln.h - 2), above: pick(ln.y + ln.h - 8)};
  })()`);
  console.log('5b) 底部绿带像素', JSON.stringify(band));

  // 截图（标定态 + 第二轨 + 大旗子）
  await ev(`(function(){ D.view0 = Math.max(0, (+D.tracks[1].offset) - 5); D.span = 60; D.spanFull = false; clampView(); draw(); })()`);
  await sleep(800);
  const s1 = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_clock_edit.png', Buffer.from(s1.data, 'base64'));

  await ev(`(function(){ setCourtEdit(false); D.spanFull = true; clampView(); draw(); })()`);
  await sleep(800);
  const s2 = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_clock_full.png', Buffer.from(s2.data, 'base64'));

  console.log('9) 异常', JSON.stringify(errs).slice(0, 600));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
