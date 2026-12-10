// 验证用户报的 7 条：左栏点击 / 右键菜单 / 缩略图裁剪 / 加轨即排 / 播放头越界 / 标定绑轨 / 图标
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8867;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_fix';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9349',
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
  if (r.exceptionDetails) return { __err: JSON.stringify(r.exceptionDetails).slice(0, 400) };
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
      const l = await (await fetch('http://127.0.0.1:9349/json/list')).json();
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
  await sleep(5000);
  const open = await ev(`(async () => {
    if (!D.path){
      const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: 'P:\\\\tracknet\\\\annot.mp4'})});
      applyOpen(await r.json());
      await new Promise(r2 => setTimeout(r2, 3500));
    }
    const G = geom();
    return {tracks: D.tracks.length, lanes: G.tracks.map(l => ({i: l.i, y: l.y, h: l.h})),
            names: D.tracks.map(t => t.name), on: D.tracks.map(t => t.on),
            muted: D.tracks.map(t => t.muted), span: D.span, view0: D.view0, spanFull: D.spanFull};
  })()`);
  console.log('0) 打开', JSON.stringify(open));
  const ln = open.lanes;

  // ---- 1) 左栏：第二轨 checkbox（x=20） ----
  const ckBefore = await ev(`D.tracks[1].on`);
  await clickCanvas(20, ln[1].y + ln[1].h / 2);
  const ckAfter = await ev(`D.tracks[1].on`);
  console.log('1) checkbox', ckBefore, '->', ckAfter, ckBefore !== ckAfter ? 'OK' : 'FAIL');

  // ---- 2) 左栏：第二轨喇叭（x=60） ----
  const muBefore = await ev(`D.tracks[1].muted`);
  await clickCanvas(60, ln[1].y + ln[1].h / 2);
  const muAfter = await ev(`D.tracks[1].muted`);
  console.log('2) 喇叭', muBefore, '->', muAfter, muBefore !== muAfter ? 'OK' : 'FAIL');

  // ---- 3) 右键第二轨（空白处，x 在中间）看菜单项 ----
  await clickCanvas(700, ln[1].y + ln[1].h / 2, 'right');
  const menu1 = await ev(`({disp: document.getElementById('menu').style.display,
     items: Array.from(document.querySelectorAll('#menu div')).map(d => d.textContent).filter(s => s && s !== '')})`);
  console.log('3) 轨道空白右键', JSON.stringify(menu1));

  // ---- 4) 右键已有标定图标（第二轨 c.t=0.8 若在视图内） ----
  const flagX = await ev(`(function(){
    D.view0 = 0; D.span = 60; D.spanFull = false; clampView(); draw();
    const tr = D.tracks[1]; const c = tr.courts[0];
    return c ? Math.round(xT(+tr.offset + c.t)) : -1; })()`);
  await sleep(400);
  if (flagX > 156 && flagX < 1200) {
    await clickCanvas(flagX + 3, ln[1].y + ln[1].h - 6, 'right');
    const menu2 = await ev(`({items: Array.from(document.querySelectorAll('#menu div')).map(d => d.textContent).filter(s => s && s !== '')})`);
    console.log('4) 图标右键(flagX=' + flagX + ')', JSON.stringify(menu2));
  } else {
    console.log('4) 图标右键 跳过 flagX=' + flagX);
  }
  await ev(`menu.style.display='none'`);

  // ---- 5) 缩略图：请求 URL 是否带 crop ----
  await ev(`(function(){ D.view0 = 0; D.span = 600; D.spanFull = false; clampView(); THUMBS.clear(); draw(); })()`);
  await sleep(2500);
  const th = await ev(`(function(){
    const all = performance.getEntriesByType('resource').filter(e => e.name.indexOf('/api/thumb') >= 0);
    const withCrop = all.filter(e => e.name.indexOf('crop=') >= 0);
    return {n: all.length, nCrop: withCrop.length, sample: (withCrop[0]||all[0]||{}).name};
  })()`);
  console.log('5) 缩略图', JSON.stringify(th));

  // ---- 6) 加轨立即重排：先锁死单轨布局，再加一轨，看 parts ----
  const add = await ev(`(async () => {
    D.tracks.forEach(t => { t.on = true; });      // 先把刚才反选的勾回来
    lockLayout();                          // 模拟「正在播放时锁定」
    const t0 = D.tracks[0];
    const payload = D.tracks.map(t => ({path:t.path, name:t.name, offset:t.offset, on:t.on,
      muted:t.muted, dur:t.dur, w:t.w, h:t.h, aud:t.aud, courts:t.courts}));
    payload.push({path:'P:\\\\tracknet\\\\pilot3min_b.mp4', name:'pilot3min_b.mp4', offset:0, on:true,
      muted:true, dur:180.033, w:1920, h:1080, aud:false, courts:[]});
    const r = await fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: t0.path, tracks: payload})});
    await r.json();
    const j2 = await (await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: t0.path})})).json();
    applyOpen(j2);
    await new Promise(r2 => setTimeout(r2, 1500));
    return {tracks: D.tracks.length, lock: D.layoutLock, parts: (D.layoutParts||[]).map(p=>p.i)};
  })()`);
  console.log('6) 重新载入三轨', JSON.stringify(add));
  const rng = await ev(`({rng: tlRange(), span: D.span, view0: D.view0, spanFull: D.spanFull})`);
  console.log('6.5) 时间轴范围', JSON.stringify(rng));

  // ---- 7) 播放头越界：seek 到 20 分钟 ----
  const ph = await ev(`(async () => {
    D.tracks.forEach(t => { t.on = true; });
    seekProject(1200);
    await new Promise(r => setTimeout(r, 900));
    return {ph: D.ph, vt: +video.currentTime.toFixed(2), dur: +D.duration.toFixed(2),
            parts: (D.layoutParts||[]).map(p=>p.i),
            mts: Array.from(document.getElementById('mtracks').children).map(el =>
              ({d: el.style.display, t: +el.currentTime.toFixed(2)}))};
  })()`);
  console.log('7) seek 到 20 分钟', JSON.stringify(ph));

  // ---- 8) 副轨标定：roiCv 是否贴到副轨元素上 ----
  const roi = await ev(`(async () => {
    const i = 1, tr = D.tracks[i];
    if (!tr.courts || !tr.courts.length) return {skip: 'no court'};
    seekProject(40); await new Promise(r => setTimeout(r, 1200));
    D.courtTrack = i; useCourtPick(i, 0); setCourtEdit(true);
    await new Promise(r => setTimeout(r, 500));
    const el = document.getElementById('mtracks').children[i-1];
    const a = el.getBoundingClientRect(), b = document.getElementById('roiCv').getBoundingClientRect();
    setCourtEdit(false);
    return {el: [Math.round(a.left), Math.round(a.top), Math.round(a.width), Math.round(a.height)],
            roiCv: [Math.round(b.left), Math.round(b.top), Math.round(b.width), Math.round(b.height)],
            match: Math.abs(a.left-b.left) < 2 && Math.abs(a.width-b.width) < 2,
            courtTrack: D.courtTrack};
  })()`);
  console.log('8) 标定绑轨', JSON.stringify(roi));

  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_fix.png', Buffer.from(s.data, 'base64'));
  console.log('9) 异常', JSON.stringify(errs).slice(0, 500));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
