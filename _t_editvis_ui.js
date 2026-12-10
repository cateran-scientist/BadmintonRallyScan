// 8879 headless Chrome：垃圾桶 / 对齐 只在勾了「编辑」时出现（且不可命中）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT_HTTP = process.argv[2] || '8879';
const URL_ = 'http://127.0.0.1:' + PORT_HTTP + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\_t_editvis_' + Date.now();
const PORT = 9395 + Math.floor(Math.random() * 15);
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
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 700));
  return r.result.value;
}
const ok = [], bad = [];
const chk = (c, msg) => { (c ? ok : bad).push(msg); console.log((c ? '  ok   ' : '  FAIL ') + msg); };

/* 在页面里装一个「数图标画了几次」的探针：包住 drawDelIcon / drawAlignIcon（都是全局函数） */
const INSTALL = `(() => {
  if (!window.__probe) {
    window.__probe = {del: 0, align: 0, on: false};
    const d0 = drawDelIcon, a0 = drawAlignIcon;
    window.drawDelIcon = function(){ if (window.__probe.on) window.__probe.del++; return d0.apply(null, arguments); };
    window.drawAlignIcon = function(){ if (window.__probe.on) window.__probe.align++; return a0.apply(null, arguments); };
  }
  window.__probe.del = 0; window.__probe.align = 0; window.__probe.on = true;
  return 1; })()`;
const READ = `(() => { const p = window.__probe; p.on = false;
  return JSON.stringify({del: p.del, align: p.align}); })()`;
/* 命中：把「某行某槽的中心」喂给 trackCtrlHit */
const HIT = (lane, kind) => `(() => { const G = geom(), R = trkCtrlRects(${lane}), ln = G.tracks[${lane}];
  const r = R['${kind}'];
  const h = trackCtrlHit(r[0] + r[1] / 2, ln.y + ln.h / 2);
  return h ? h.kind + ':' + h.i : null; })()`;
/* 真实鼠标点：返回页面坐标 */
const PT = (lane, kind) => `(() => { const G = geom(), R = trkCtrlRects(${lane}), ln = G.tracks[${lane}];
  const r = R['${kind}'], b = cv.getBoundingClientRect();
  return {x: b.left + r[0] + r[1] / 2, y: b.top + ln.y + ln.h / 2}; })()`;
async function click(p) {
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: p.x, y: p.y, button: 'left', clickCount: 1 });
  await sleep(90);
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: p.x, y: p.y, button: 'left', clickCount: 1 });
  await sleep(450);
}
async function toggleEdit() {
  const b = await ev(`(() => { const b = (D.vbtn || []).find(x => x.label === '编辑');
    const r = cv.getBoundingClientRect();
    return {x: r.left + b.x + 3, y: r.top + b.y + b.h / 2}; })()`);
  await click(b);
}

(async () => {
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(PORT_HTTP));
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
  await sleep(4000);
  let ready = false;
  for (let i = 0; i < 60; i++) {
    try { ready = await ev(`!!(typeof D !== 'undefined' && D && D.path && D.tracks && D.tracks.length >= 3)`); } catch (e) {}
    if (ready) break;
    await sleep(700);
  }
  console.log('READY ' + ready);
  chk(ready, '页面就绪（三轨项目已接上）');
  await ev(`window.__err=[];window.addEventListener('error',e=>window.__err.push(String(e.message)));` +
           `window.__cfm=[];window.confirm=(m)=>{window.__cfm.push(String(m));return true};` +
           `window.__toast=[];const _ot=window.toast;window.toast=(s,ms)=>{window.__toast.push(String(s));try{return _ot&&_ot(s,ms)}catch(e){}};` +
           `seekProject(40); 1`);
  await sleep(600);

  // ---------- 1) 不勾「编辑」：图标不画、也点不中 ----------
  const geo = await ev(`JSON.stringify({offAdj: D.offAdj,
    r0: trkCtrlRects(0), r1: trkCtrlRects(1), r2: trkCtrlRects(2),
    n: D.tracks.length, names: D.tracks.map(t=>t.name),
    delHit0: null})`);
  const g0 = JSON.parse(geo);
  console.log('GEO ' + geo);
  chk(g0.offAdj === false, '刚打开项目：「编辑」不勾');
  chk(g0.r0.del && g0.r1.align && !g0.r0.align, '槽位几何照旧（垃圾桶所有轨、对齐只副轨）');

  await ev(INSTALL); await ev(`draw(); 1`);
  const drew0 = JSON.parse(await ev(READ));
  console.log('DREW-OFF ' + JSON.stringify(drew0));
  chk(drew0.del === 0, '不勾编辑：垃圾桶一次都没画（实际 ' + drew0.del + '）');
  chk(drew0.align === 0, '不勾编辑：对齐一次都没画（实际 ' + drew0.align + '）');

  const hitOff = await ev(`JSON.stringify({
    del0: ${HIT(0, 'del')}, align1: ${HIT(1, 'align')}, align2: ${HIT(2, 'align')},
    chk1: ${HIT(1, 'chk')}, mute1: ${HIT(1, 'mute')} })`);
  console.log('HIT-OFF ' + hitOff);
  const ho = JSON.parse(hitOff);
  chk(ho.del0 === null, '不勾编辑：第 1 行垃圾桶位置点不中（' + ho.del0 + '）');
  chk(ho.align1 === null && ho.align2 === null, '不勾编辑：对齐位置点不中（' + ho.align1 + '/' + ho.align2 + '）');
  chk(ho.chk1 === 'chk:1' && ho.mute1 === 'mute:1', '眼睛 / 喇叭照旧可命中（不误伤）');

  // 真的用鼠标点第 1 行的垃圾桶位置：不许删轨、不许弹确认
  const nBefore = g0.n;
  await click(await ev(PT(0, 'del')));
  const afterOff = await ev(`JSON.stringify({n: D.tracks.length, cfm: window.__cfm.length,
    names: D.tracks.map(t=>t.name), toasts: window.__toast.slice(-2)})`);
  console.log('OFF-CLICK ' + afterOff);
  const jo = JSON.parse(afterOff);
  chk(jo.n === nBefore, '不勾编辑时点那个位置不会删轨（仍有 ' + jo.n + ' 条）');
  chk(jo.cfm === 0, '不勾编辑时点那个位置不弹删轨确认框');
  chk(jo.toasts.indexOf('已移除') < 0, '也没有「已移除」提示');

  // ---------- 2) 勾上「编辑」：两颗图标出现、可点 ----------
  await ev(`window.__probe.del = 0; window.__probe.align = 0; window.__probe.on = true; 1`);
  await toggleEdit();
  const adjOn = await ev(`JSON.stringify({offAdj: D.offAdj, probe: (() => { const p = window.__probe;
    p.on = false; return {del: p.del, align: p.align}; })(),
    hits: {del0: ${HIT(0, 'del')}, del1: ${HIT(1, 'del')}, align1: ${HIT(1, 'align')},
           align2: ${HIT(2, 'align')}},
    r0: trkCtrlRects(0), r2: trkCtrlRects(2)})`);
  console.log('ADJ-ON ' + adjOn);
  const jn = JSON.parse(adjOn);
  chk(jn.offAdj === true, '勾上「编辑」');
  chk(jn.probe.del >= 3, '勾上后垃圾桶被画出来（画了 ' + jn.probe.del + ' 次，≥ 轨道数 3）');
  chk(jn.probe.align >= 2, '勾上后对齐被画出来（画了 ' + jn.probe.align + ' 次，= 副轨数 2）');
  chk(jn.hits.del0 === 'del:0' && jn.hits.del1 === 'del:1', '勾上后垃圾桶可命中（第 1 行也有）');
  chk(jn.hits.align1 === 'align:1' && jn.hits.align2 === 'align:2', '勾上后对齐可命中（副轨两行）');
  chk(jn.r0.nameX === g0.r0.nameX && jn.r2.nameX === g0.r2.nameX,
      '槽位与名称起点没动（nameX ' + g0.r0.nameX + ' → ' + jn.r0.nameX + '），勾来勾去名字不左右跳');

  // ---------- 3) 勾上时点垃圾桶仍然能删（而且只删一条） ----------
  await ev(`window.__toast = []; 1`);
  await click(await ev(PT(2, 'del')));
  const del1 = await ev(`JSON.stringify({n: D.tracks.length, cfm: window.__cfm.slice(-1),
    names: D.tracks.map(t=>t.name), toasts: window.__toast.slice(-2)})`);
  console.log('DEL-ONE ' + del1);
  const jd = JSON.parse(del1);
  chk(jd.n === nBefore - 1, '勾上编辑后点垃圾桶正常删掉一条（' + nBefore + ' → ' + jd.n + '）');
  chk(jd.cfm.length === 1, '删副轨只弹一次确认框（未被 pointerdown/up 双触发）');

  // ---------- 4) 再取消勾：图标又消失、又点不中 ----------
  await ev(`window.__probe.del = 0; window.__probe.align = 0; window.__probe.on = true; 1`);
  await toggleEdit();
  const off2 = await ev(`JSON.stringify({offAdj: D.offAdj,
    probe: (() => { const p = window.__probe; p.on = false; return {del: p.del, align: p.align}; })(),
    del0: ${HIT(0, 'del')}, err: window.__err})`);
  console.log('OFF-AGAIN ' + off2);
  const jf = JSON.parse(off2);
  chk(jf.offAdj === false, '再点一次「编辑」：取消勾选');
  chk(jf.probe.del === 0 && jf.probe.align === 0, '取消勾选后两颗图标又都不画了');
  chk(jf.del0 === null, '取消勾选后垃圾桶位置再次点不中');
  chk((jf.err || []).length === 0, '运行时异常 0');

  console.log('\nPASS ' + ok.length + ' / FAIL ' + bad.length);
  chrome.kill();
  process.exit(bad.length ? 1 : 0);
})().catch(e => { console.log('ERR ' + e.message); chrome.kill(); process.exit(2); });
