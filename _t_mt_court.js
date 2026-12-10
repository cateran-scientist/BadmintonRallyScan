// 多轨 + 场地标定：裁剪框是否生效、轨道图标右键能否「编辑/删除」
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8868;
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_court';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9342',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1000', 'http://127.0.0.1:' + PORT + '/?c=' + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map(); const errs = [];
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
const mouse = async (type, x, y, button = 'left', clickCount = 0) =>
  send('Input.dispatchMouseEvent', { type, x, y, button, clickCount,
    buttons: type === 'mouseReleased' ? 0 : (button === 'left' ? 1 : 2) });

(async () => {
  for (let i = 0; i < 60; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9342/json/list')).json();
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
    } else if (m.method === 'Runtime.exceptionThrown') {
      errs.push(m.params.exceptionDetails.text);
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(7000);

  const nt = await ev(`D.tracks.length`);
  if (nt < 2){
    await ev(`(async () => { const t0 = D.tracks[0];
      await fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: t0.path, tracks: [
          {path: t0.path, name: t0.name, offset: 0, on: true, muted: false,
           dur: t0.dur, w: t0.w, h: t0.h, courts: t0.courts},
          {path: 'P:\\\\tracknet\\\\clip10m.mp4', name: 'second_angle.mp4', offset: 0,
           on: true, muted: true, dur: 600.61, w: 1920, h: 1080, courts: []}]})});
      return 1; })()`);
    await send('Page.reload'); await sleep(9000);
  }

  // 给第 2 轨加两条场地标定（0:00 与 3:00），看裁剪框是否跟时间切换
  const st = await ev(`(async () => {
    const c1 = D.tracks[0].courts[0] ? D.tracks[0].courts[0].court : null;
    if (!c1) return {err: '主轨没有场地标定'};
    D.tracks[1].courts = [{t: 0, court: normCourt(c1)},
                          {t: 180, court: normCourt(c1)}];
    D.tracks[1].offset = 0;
    saveTracksSoon(30);
    await new Promise(r => setTimeout(r, 400));
    return {main: D.tracks[0].courts.map(c => +c.t),
            second: D.tracks[1].courts.map(c => +c.t), off: D.tracks[1].offset};
  })()`);
  console.log('1) 标定写盘', JSON.stringify(st));

  const chk = async t => {
    await ev(`(async () => { document.getElementById('v').currentTime = ${t};
        await new Promise(r => setTimeout(r, 1400)); tickTracks(true); return 1; })()`);
    await sleep(400);
    const r = await ev(`(function(){
      const cells = (D.trackCell||[]);
      const f = c => c && c.crop ? [c.crop.x.toFixed(3), c.crop.y.toFixed(3),
                                    c.crop.w.toFixed(3), c.crop.h.toFixed(3)] : null;
      const el = document.getElementById('mtracks').children[0];
      return {t: +document.getElementById('v').currentTime.toFixed(1),
              parts: (D.layoutParts||[]).map(p=>p.i), cols: D.layoutCols,
              mainCrop: f(cells[0]), subCrop: f(cells[1]),
              mainClip: document.getElementById('v').style.clipPath,
              subClip: el ? el.style.clipPath : null,
              subW: el ? el.style.width : null, subDisplay: el ? el.style.display : null,
              courtAt: (function(){ const c = courtOfTrackAt(D.tracks[1], ${t});
                 return c ? [c.lines.length, !!c.netPx] : null; })()};
    })()`);
    return r;
  };
  console.log('2) t=10s  ', JSON.stringify(await chk(10)));
  console.log('3) t=200s ', JSON.stringify(await chk(200)));

  // 场地图标右键：点在图标所在的 x 上，菜单应出现「编辑 / 删除」
  const geo = await ev(`(function(){
    const g = geom(); const ln = g.tracks[1];
    const r = document.getElementById('cv').getBoundingClientRect();
    const x = xT(D.tracks[1].offset + D.tracks[1].courts[0].t);
    return {cx: r.left + x, cy: r.top + ln.y + ln.h - 9, x, ln};
  })()`);
  await mouse('mousePressed', geo.cx, geo.cy, 'right', 1);
  await mouse('mouseReleased', geo.cx, geo.cy, 'right', 1);
  await sleep(400);
  const m1 = await ev(`({disp: getComputedStyle(document.getElementById('menu')).display,
      items: Array.from(document.querySelectorAll('#menu div')).map(d => d.textContent)})`);
  console.log('4) 图标右键菜单', JSON.stringify(m1));

  // 删除第一条标定
  await ev(`(function(){ const it = Array.from(document.querySelectorAll('#menu div'))
      .find(d => /删除场地标线/.test(d.textContent)); if (it) it.click(); return !!it; })()`);
  await sleep(700);
  const st2 = await ev(`(async () => { await new Promise(r=>setTimeout(r,500));
      const j = await (await fetch('/api/state')).json();
      return {前端: D.tracks[1].courts.map(c=>+c.t),
              落盘: ((j.tracks||[])[1]||{}).courts ? j.tracks[1].courts.map(c=>+c.t) : null,
              toast: (document.getElementById('toast')||{}).textContent}; })()`);
  console.log('5) 删除标定', JSON.stringify(st2));

  // 恢复成一条，截图看裁剪
  await ev(`(async () => { D.tracks[1].courts = [{t:0, court: normCourt(D.tracks[0].courts[0].court)}];
      document.getElementById('v').currentTime = 60; saveTracksSoon(30);
      await new Promise(r => setTimeout(r, 1500)); tickTracks(true); return 1; })()`);
  await sleep(800);
  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_court.png', Buffer.from(s.data, 'base64'));
  console.log('6) 异常', JSON.stringify(errs));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
