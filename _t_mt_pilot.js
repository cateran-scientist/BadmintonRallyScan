// 用真实双机位素材（pilot3min + pilot3min_b，均无音轨）走一遍「用户试用路径」
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8867;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_pilot';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9341',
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
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
};

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9341/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(':' + PORT));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  if (!ws) throw new Error('chrome 没起来');
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) {
      const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result);
    } else if (m.method === 'Runtime.exceptionThrown'){
      errs.push(m.params.exceptionDetails.text + ' ' +
        (m.params.exceptionDetails.exception && m.params.exceptionDetails.exception.description || ''));
    } else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error'){
      errs.push(m.params.args.map(a => a.value || a.description).join(' '));
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(4000);

  // 1) 打开第一视频 pilot3min.mp4（无音轨）
  const op = await ev(`(async () => {
    try {
      const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: 'P:\\\\tracknet\\\\pilot3min.mp4'})});
      const j = await r.json();
      if (j.error) return {err: j.error, code: r.status};
      applyOpen(j);
      await new Promise(r2 => setTimeout(r2, 3000));
      return {ok: 1, path: D.path, tracks: D.tracks.map(t => ({name: t.name, dur: t.dur, aud: t.aud, on: t.on}))};
    } catch(e){ return {err: e.message}; }
  })()`);
  console.log('1) 打开第一视频', JSON.stringify(op));

  // 2) 走真实「+」的服务端一半：/api/track/pick 需要文件框，这里直接复用它的返回结构注入
  const add = await ev(`(async () => {
    const t0 = D.tracks[0];
    const payload = [
      {path: t0.path, name: t0.name, offset: 0, on: true, muted: false,
       dur: t0.dur, w: t0.w, h: t0.h, aud: t0.aud, courts: t0.courts || []},
      {path: 'P:\\\\tracknet\\\\pilot3min_b.mp4', name: 'pilot3min_b.mp4', offset: 0, on: true, muted: true,
       dur: 180.033, w: 1920, h: 1080, aud: false, courts: []}
    ];
    const r = await fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: t0.path, tracks: payload})});
    return await r.json();
  })()`);
  console.log('2) 写入两轨', JSON.stringify(add).slice(0, 300));

  await send('Page.reload'); await sleep(7000);
  const boot = await ev(`(async () => {
    try{
      if (!D.path){
        const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({path: 'P:\\\\tracknet\\\\pilot3min.mp4'})});
        applyOpen(await r.json());
        await new Promise(r2 => setTimeout(r2, 3500));
      }
      return {manual: 1, tracks: D.tracks.length, names: D.tracks.map(t => t.name), aud: D.tracks.map(t => t.aud)};
    } catch(e){ return {err: e.message}; }
  })()`);
  console.log('2.5) 重载自检', JSON.stringify(boot));

  // 3) t=90：两条都应有画面（offset 都是 0）
  await ev(`(async () => { const v = document.getElementById('v'); v.currentTime = 90;
     await new Promise(r => setTimeout(r, 1500)); return 1; })()`);
  await sleep(1200);
  const st1 = await ev(`({
    t: +document.getElementById('v').currentTime.toFixed(2),
    parts: (D.layoutParts||[]).map(p => p.i),
    cols: D.layoutCols,
    cells: (D.trackCell||[]).map(c => c.box && [Math.round(c.box.x), Math.round(c.box.y), Math.round(c.box.w), Math.round(c.box.h)]),
    mts: Array.from(document.getElementById('mtracks').children).map(el => ({
      disp: el.style.display, rs: el.readyState, t: +el.currentTime.toFixed(2),
      paused: el.paused, w: el.style.width, l: el.style.left, err: el.error ? el.error.code : 0}))
  })`);
  console.log('3) t=90 并列', JSON.stringify(st1));

  // 4) 主轨像素采样（确认主画面真的有内容、没被裁坏）
  const px = await ev(`(function(){
    const v = document.getElementById('v');
    const c = document.createElement('canvas'); c.width = 32; c.height = 18;
    const g = c.getContext('2d');
    try { g.drawImage(v, 0, 0, 32, 18); } catch(e){ return {err: e.message}; }
    const d = g.getImageData(0, 0, 32, 18).data;
    let s = 0, mx = 0;
    for (let i = 0; i < d.length; i += 4){ const l = d[i] + d[i+1] + d[i+2]; s += l; mx = Math.max(mx, l); }
    return {mean: Math.round(s / (d.length / 4)), max: mx, rs: v.readyState,
            vw: v.videoWidth, vh: v.videoHeight, clip: v.style.clipPath};
  })()`);
  console.log('4) 主轨像素', JSON.stringify(px));

  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_pilot.png', Buffer.from(s.data, 'base64'));

  // 5) 把第二轨挪到 120 s 之后：t=90 时它还没开始 → 应该只剩主轨
  await ev(`(async () => { D.tracks[1].offset = 120; saveTracksSoon(20);
     document.getElementById('v').currentTime = 90;
     await new Promise(r => setTimeout(r, 1200)); return 1; })()`);
  await sleep(600);
  const st2 = await ev(`({parts: (D.layoutParts||[]).map(p => p.i), mts: document.getElementById('mtracks').children.length,
     vrect: (function(){ const r = document.getElementById('v').getBoundingClientRect();
       return [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)]; })()})`);
  console.log('5) offset=120, t=90（第二轨未开始）', JSON.stringify(st2));

  // 6) 给第二轨加一条场地标定（种子取第一轨），看裁剪框
  const cb = await ev(`(async () => {
    const t0 = D.tracks[0];
    const seed = (t0.courts && t0.courts.length) ? t0.courts[0].court : null;
    D.tracks[1].offset = 0; D.tracks[1].courts = [{t: 0, court: seed}];
    saveTracksSoon(20);
    document.getElementById('v').currentTime = 90;
    await new Promise(r => setTimeout(r, 1200));
    const b = cropBoxOfFor(D.tracks[1], 90);
    return {hasSeed: !!seed, box: b ? [+b.x.toFixed(3), +b.y.toFixed(3), +b.w.toFixed(3), +b.h.toFixed(3)] : null,
            areas: (CROP_DBG||null)};
  })()`);
  console.log('6) 第二轨裁剪框', JSON.stringify(cb).slice(0, 400));

  const s2 = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_pilot2.png', Buffer.from(s2.data, 'base64'));
  console.log('7) 异常', JSON.stringify(errs).slice(0, 800));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
