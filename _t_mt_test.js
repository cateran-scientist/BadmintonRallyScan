// 多视频轨道：加载 / 加轨 / 裁剪 / 并列播放 冒烟测试（隔离端口 8868）
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8868;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_test';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9339',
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
      const l = await (await fetch('http://127.0.0.1:9339/json/list')).json();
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
  await sleep(4500);

  const st1 = await ev(`({
    path: D.path, tracks: D.tracks.length, dur: D.duration,
    span: D.span, view0: D.view0,
    cvH: document.getElementById('cv').style.height,
    hasVtitle: !!geom().vtitle, lanes: (geom().tracks||[]).length,
    cells: (D.trackCell||[]).length,
    videoW: document.getElementById('v').style.width,
    videoH: document.getElementById('v').style.height,
    crops: (D.tracks[0].courts||[]).length,
    cropBox: (function(){ const b = cropBoxOfFor(D.tracks[0], 0); return b ? [b.x.toFixed(3), b.y.toFixed(3), b.w.toFixed(3), b.h.toFixed(3)] : null; })()
  })`);
  console.log('1) 初始', JSON.stringify(st1));

  // 注入第二条轨道（用同一个文件模拟第二机位，offset=30）
  const add = await ev(`(async () => {
    const t0 = D.tracks[0];
    const payload = [{
      path: t0.path, name: t0.name, offset: 0, on: true, muted: false,
      dur: t0.dur, w: t0.w, h: t0.h, courts: t0.courts
    }, {
      path: 'P:\\\\tracknet\\\\clip10m.mp4', name: 'second_angle.mp4', offset: 30, on: true, muted: true,
      dur: 600.61, w: 1920, h: 1080, courts: []
    }];
    const r = await fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({path: t0.path, tracks: payload})});
    return await r.json();
  })()`);
  console.log('2) 写入两轨', JSON.stringify(add));

  await send('Page.reload'); await sleep(8000);
  // 页面自己没打开（或打开失败）时，这里手动走一遍，顺便把异常带出来
  const boot = await ev(`(async () => {
    try {
      if (!D.path){
        const r = await fetch('/api/open', {method:'POST', headers:{'Content-Type':'application/json'},
          body: JSON.stringify({path: 'P:\\\\tracknet\\\\annot.mp4'})});
        const info = await r.json();
        applyOpen(info);
        await new Promise(r2 => setTimeout(r2, 2500));
        return {manual: 1, ok: 1, tracks: D.tracks.length, path: D.path};
      }
      return {manual: 0, ok: 1, tracks: D.tracks.length, path: D.path, tab: sessionStorage.getItem('tn_tab_path')};
    } catch (e){
      return {ok: 0, err: e.message, stack: String(e.stack || '').slice(0, 600)};
    }
  })()`);
  console.log('2.5) 启动自检', JSON.stringify(boot));
  const st2 = await ev(`({
    tracks: D.tracks.length,
    offsets: D.tracks.map(t => t.offset),
    names: D.tracks.map(t => t.name),
    tokens: D.tracks.map(t => !!t.token),
    lanes: (geom().tracks||[]).length,
    cvH: document.getElementById('cv').style.height,
    lck: D.layoutLock,
    parts: (D.layoutParts||[]).map(p => p.i),
    cells: (D.trackCell||[]).map(c => c.box && [Math.round(c.box.x), Math.round(c.box.y), Math.round(c.box.w), Math.round(c.box.h)]),
    vrect: (function(){ const r = document.getElementById('v').getBoundingClientRect(); return [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)]; })(),
    mts: document.getElementById('mtracks').children.length,
    vclip: document.getElementById('v').style.clipPath
  })`);
  console.log('3) 重载后（t=0，只有主轨）', JSON.stringify(st2));

  // 跑到 40 秒：两条轨道都应有画面
  await ev(`(async () => { const v = document.getElementById('v'); v.currentTime = 40;
     await new Promise(r => setTimeout(r, 1200)); return 1; })()`);
  await sleep(600);
  const st3 = await ev(`({
    t: document.getElementById('v').currentTime,
    parts: (D.layoutParts||[]).map(p => p.i),
    cols: D.layoutCols,
    cells: (D.trackCell||[]).map(c => c.box && [Math.round(c.box.x), Math.round(c.box.y), Math.round(c.box.w), Math.round(c.box.h)]),
    mts: Array.from(document.getElementById('mtracks').children).map(el => ({
      disp: el.style.display, t: +el.currentTime.toFixed(2), paused: el.paused,
      w: el.style.width, l: el.style.left})),
    vrect: (function(){ const r = document.getElementById('v').getBoundingClientRect(); return [Math.round(r.left), Math.round(r.top), Math.round(r.width), Math.round(r.height)]; })()
  })`);
  console.log('4) t=40s（两轨并列）', JSON.stringify(st3));

  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_test.png', Buffer.from(s.data, 'base64'));
  // 画面是否真的有内容（不能只信截图：headless 有时截不到视频层）
  const px = await ev(`(function(){
    const v = document.getElementById('v');
    const c = document.createElement('canvas'); c.width = 24; c.height = 14;
    const g = c.getContext('2d');
    try { g.drawImage(v, 0, 0, 24, 14); } catch(e){ return {err: e.message}; }
    const d = g.getImageData(0, 0, 24, 14).data;
    let s = 0, mx = 0;
    for (let i = 0; i < d.length; i += 4){ const l = d[i] + d[i+1] + d[i+2]; s += l; mx = Math.max(mx, l); }
    return {mean: Math.round(s / (d.length / 4)), max: mx,
            rs: v.readyState, vw: v.videoWidth, vh: v.videoHeight,
            t: +v.currentTime.toFixed(2), clip: v.style.clipPath,
            src: (v.src || '').slice(-40), err: v.error ? v.error.code : 0,
            ns: v.networkState, paused: v.paused, dur: +v.duration.toFixed(2),
            empty: getComputedStyle(document.getElementById('empty')).display,
            emptyTxt: document.getElementById('empty').textContent};
  })()`);
  console.log('5) 主轨画面采样', JSON.stringify(px));
  const rel = await ev(`(async () => {
    const v = document.getElementById('v');
    const before = {rs: v.readyState, ns: v.networkState, src: v.src.slice(-30)};
    v.src = '/video?token=' + D.token; v.load();
    await new Promise(r => setTimeout(r, 4000));
    const res = performance.getEntriesByType('resource')
      .filter(e => e.name.indexOf('/video') >= 0)
      .map(e => ({n: e.name.slice(-24), dur: Math.round(e.duration), size: e.transferSize}));
    return {before, rs: v.readyState, vw: v.videoWidth, vh: v.videoHeight,
            dur: isFinite(v.duration) ? +v.duration.toFixed(2) : null,
            err: v.error ? v.error.code : 0, res};
  })()`);
  console.log('5.5) 手动重设 src', JSON.stringify(rel));
  const netp = await ev(`(async () => {
    const t0 = performance.now();
    const r = await fetch('/api/thumb?path=' + encodeURIComponent(D.tracks[0].path) + '&t=62.00&w=128');
    const b = await r.arrayBuffer();
    return {st: r.status, len: b.byteLength, ms: Math.round(performance.now() - t0)};
  })()`);
  console.log('6) 缩略图单请求', JSON.stringify(netp));
  // 缩略图：等一会再截一张（抽帧是异步的）
  await sleep(14000);
  const thumbs = await ev(`({n: THUMBS.size, loaded: Array.from(THUMBS.values()).filter(i => i.complete && i.naturalWidth).length})`);
  console.log('5) 缩略图', JSON.stringify(thumbs));
  const s2 = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_test2.png', Buffer.from(s2.data, 'base64'));
  console.log('6) 异常', JSON.stringify(errs));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
