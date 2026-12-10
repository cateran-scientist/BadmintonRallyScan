// 多轨交互测试：拖动 offset / 右键菜单 / 场地标线增删 / 第一轨限制 / 「对齐」按钮
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8868;
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_inter';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9341',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1680,1000', 'http://127.0.0.1:' + PORT + '/?i=' + Date.now()], { stdio: 'ignore' });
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
    } else if (m.method === 'Runtime.exceptionThrown') {
      errs.push(m.params.exceptionDetails.text + ' ' +
        ((m.params.exceptionDetails.exception || {}).description || ''));
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(6000);

  // 保证有两条轨道（上一轮测试可能把第 2 轨删了）
  const nt = await ev(`D.tracks.length`);
  if (nt < 2){
    await ev(`(async () => {
      const t0 = D.tracks[0];
      const r = await fetch('/api/state', {method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path: t0.path, tracks: [
          {path: t0.path, name: t0.name, offset: 0, on: true, muted: false,
           dur: t0.dur, w: t0.w, h: t0.h, courts: t0.courts},
          {path: 'P:\\\\tracknet\\\\clip10m.mp4', name: 'second_angle.mp4', offset: 30,
           on: true, muted: true, dur: 600.61, w: 1920, h: 1080, courts: []}]})});
      return await r.json();
    })()`);
    await send('Page.reload');
    await sleep(9000);
  }

  // 轨道几何：取第 2 条轨道的中心 y，以及 xOf(时间轴 40 s) 的 x
  const geo = await ev(`(function(){
    const g = geom(); const ln = g.tracks[1]; const c = document.getElementById('cv');
    const r = c.getBoundingClientRect();
    const cssX = r.width / W, cssY = r.height / H;
    const pxPerSec = (W - PADL - PADR) / D.span;
    return {ln, W, H, left: r.left, top: r.top, sx: cssX, sy: cssY,
            y: ln.y + ln.h / 2, x: xOf(40), pxPerSec, off: D.tracks[1].offset,
            winW: window.innerWidth, winH: window.innerHeight};
  })()`);
  const P = (x, y) => [geo.left + x * geo.sx, geo.top + y * geo.sy];
  console.log('轨道几何', JSON.stringify(geo));

  // ---- 1) 拖动第 2 轨：往右 80 css px ----
  const [mx, my] = P(geo.x, geo.y);
  const dxCss = 80 / geo.sx;               // 80 css px 换算回画布 px
  const want = 80 / geo.sx / geo.pxPerSec; // 期望位移（秒）
  await mouse('mousePressed', mx, my, 'left', 1);
  await mouse('mouseMoved', mx + 20, my);
  await mouse('mouseMoved', mx + 40, my);
  await mouse('mouseMoved', mx + 80, my);
  await mouse('mouseReleased', mx + 80, my);
  await sleep(500);
  const drag = await ev(`({off: D.tracks[1].offset, tdrag: D.tdrag,
      saved: null})`);
  const dOff = await ev(`(async () => { await new Promise(r=>setTimeout(r,700));
      const j = await (await fetch('/api/state')).json();
      return {srv: (j.tracks||[]).map(t=>t.offset)}; })()`);
  console.log('1) 拖动后 offset', JSON.stringify({ 画布位移px: Math.round(dxCss), 期望位移s: +want.toFixed(2), ...drag, 落盘: dOff.srv }));

  // ---- 2) 右键第 2 轨 → 菜单项 ----
  await mouse('mousePressed', mx, my, 'right', 1);
  await mouse('mouseReleased', mx, my, 'right', 1);
  await sleep(400);
  const m1 = await ev(`({disp: getComputedStyle(document.getElementById('menu')).display,
      items: Array.from(document.querySelectorAll('#menu div')).map(d => d.textContent)})`);
  console.log('2) 右键菜单', JSON.stringify(m1));

  // ---- 3) 点「新增场地标线」→ 应进入编辑并新增到第 2 轨 ----
  await ev(`(function(){ const it = Array.from(document.querySelectorAll('#menu div'))
      .find(d => /新增场地标线/.test(d.textContent)); if (it) it.click(); return !!it; })()`);
  await sleep(600);
  const st3 = await ev(`({courts: D.tracks.map(t => (t.courts||[]).map(c=>+c.t.toFixed(2))),
      pick: D.courtPick, editing: (typeof D.courtEdit === 'boolean') ? D.courtEdit : undefined,
      editBtn: document.getElementById('courtEditBtn').textContent,
      toast: (document.getElementById('toast')||{}).textContent})`);
  console.log('3) 第2轨加场地标定', JSON.stringify(st3));

  // ---- 4) 同位置右键第 1 轨 → 应报错（第一轨只允许一条） ----
  await ev(`(function(){ D.tracks[0].courts = D.tracks[0].courts.slice(0,1); return 1; })()`);
  const g1 = await ev(`(function(){ const g = geom(); const ln = g.tracks[0];
      const r = document.getElementById('cv').getBoundingClientRect();
      return {y: r.top + (ln.y + ln.h/2) * (r.height/H), x: r.left + xOf(40) * (r.width/W)}; })()`);
  await mouse('mousePressed', g1.x, g1.y, 'right', 1);
  await mouse('mouseReleased', g1.x, g1.y, 'right', 1);
  await sleep(300);
  const items1 = await ev(`Array.from(document.querySelectorAll('#menu div')).map(d => d.textContent)`);
  await ev(`(function(){ const it = Array.from(document.querySelectorAll('#menu div'))
      .find(d => /新增场地标线/.test(d.textContent)); if (it) it.click(); return 1; })()`);
  await sleep(400);
  const st4 = await ev(`({n: (D.tracks[0].courts||[]).length,
      toast: (document.getElementById('toast')||{}).textContent})`);
  console.log('4) 第一轨加标定（应被拦）', JSON.stringify({ 菜单: items1, ...st4 }));

  // ---- 5) 「对齐」：clip10m 开头与 annot 开头相同；把 offset 故意设成 3，应被拉回 ~0 ----
  await ev(`(async () => { D.tracks[1].offset = 3; saveTracksSoon(10); draw(); return 1; })()`);
  await sleep(400);
  await ev(`document.getElementById('tvidAlign').click()`);
  for (let i = 0; i < 30; i++) {
    await sleep(1000);
    const busy = await ev(`({busy: D.alignBusy, off: D.tracks[1].offset,
        toast: (document.getElementById('toast')||{}).textContent})`);
    if (!busy.busy) { console.log('5) 对齐结果', JSON.stringify(busy)); break; }
    if (i === 29) console.log('5) 对齐超时', JSON.stringify(busy));
  }

  // ---- 6) 主轨（第一轨）也可以偏移：拖它，时间轴范围应随之变化 ----
  const dragMain = await ev(`(async () => {
    const before = {off: D.tracks[0].offset, rng: tlRange(), span: D.span, view0: D.view0};
    D.tracks[0].offset = 20; clampView(); draw();
    await new Promise(r => setTimeout(r, 300));
    const g = geom(); const ln = g.tracks[0];
    return {before, after: {off: D.tracks[0].offset, rng: tlRange(), span: D.span, view0: D.view0},
            xAtOff: xT(20 + 5), xFirstPx: PADL};
  })()`);
  console.log('6) 主轨偏移', JSON.stringify(dragMain));
  // 恢复
  await ev(`(async () => { D.tracks[0].offset = 0; clampView(); draw(); return 1; })()`);

  // ---- 7) 「-」删除第 2 轨 ----
  const before = await ev(`D.tracks.length`);
  await ev(`(function(){ const b = document.querySelector('#mtracks') && 1;
      // 左栏「-」按钮：轨道行左侧第 2 个控件
      return 1; })()`);
  const rm = await ev(`(async () => { trackRemove(D.tracks.length - 1);
      await new Promise(r=>setTimeout(r,700));
      const j = await (await fetch('/api/state')).json();
      return {前端: D.tracks.length, 落盘: (j.tracks||[]).length, els: document.getElementById('mtracks').children.length}; })()`);
  console.log('6) 删除第2轨', JSON.stringify({ before, ...rm }));

  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\mt_inter.png', Buffer.from(s.data, 'base64'));
  console.log('7) 异常', JSON.stringify(errs));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
