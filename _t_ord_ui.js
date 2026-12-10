// 8877 headless Chrome：勾「编辑」→ 左栏出现抓取点；拖抓取点换轨道顺序；
// 副轨互换不重装、不弹确认；拖到第 1 位要确认、要走服务端换主视频
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT_HTTP = process.argv[2] || '8877';
const URL_ = 'http://127.0.0.1:' + PORT_HTTP + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\_t_ord_ui_' + Date.now();
const PORT = 9380 + Math.floor(Math.random() * 15);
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
    try { ready = await ev(`!!(typeof D !== 'undefined' && D && D.path && D.tracks && D.tracks.length >= 2)`); } catch (e) {}
    if (ready) break;
    await sleep(700);
  }
  console.log('READY ' + ready);
  await ev(`window.__err=[];window.addEventListener('error',e=>window.__err.push(String(e.message)));` +
           `window.__cfm=[];window.confirm=(m)=>{window.__cfm.push(String(m));return true};` +
           `window.__toast=[];const _ot=window.toast;window.toast=(s,ms)=>{window.__toast.push(String(s));try{return _ot&&_ot(s,ms)}catch(e){}};` +
           `seekProject(40); 1`);
  await sleep(700);

  const before = await ev(`JSON.stringify({
    path: D.path, names: D.tracks.map(t=>t.name), offAdj: D.offAdj,
    grip0: trkCtrlRects(0).grip, nameX0: trkCtrlRects(0).nameX,
    gripHitNoAdj: (() => { const G = geom(), R = trkCtrlRects(0), ln = G.tracks[0];
      return !!trackCtrlHit(R.grip[0] + R.grip[1]/2, ln.y + ln.h/2); })(),
    btnLabels: (D.vbtn || []).map(b => b.label),
    man: (D.manEvents||[]).length, hits: (D.hits||[]).length,
    autoRaw: (D.autoRaw||[]).length,
    phn: +(phNow()).toFixed(2)
  })`);
  console.log('BEFORE ' + before);
  const j0 = JSON.parse(before);
  chk(j0.names.length === 3, '初始三轨');
  chk(j0.offAdj === false, '刚打开项目：编辑开关是不勾的');
  chk(Array.isArray(j0.grip0) && j0.grip0.length === 2, '抓取点槽位存在（几何）');
  chk(j0.gripHitNoAdj === false, '不勾编辑时抓取点不可命中（不误触）');
  chk(j0.btnLabels.indexOf('编辑') >= 0 && j0.btnLabels.indexOf('偏移调整') < 0,
      '标题行按钮已改名「编辑」');

  // 点「编辑」勾选框
  const editPt = await ev(`(() => { const b = (D.vbtn||[]).find(x=>x.label==='编辑');
    const r = cv.getBoundingClientRect();
    return {x: r.left + b.x + 3, y: r.top + b.y + b.h/2}; })()`);
  for (const type of ['mousePressed', 'mouseReleased']) {
    await send('Input.dispatchMouseEvent', { type, x: editPt.x, y: editPt.y, button: 'left', clickCount: 1 });
    await sleep(80);
  }
  await sleep(400);
  const adj = await ev(`JSON.stringify({
    offAdj: D.offAdj,
    gripHit: (() => { const G = geom(), R = trkCtrlRects(0), ln = G.tracks[0];
      const h = trackCtrlHit(R.grip[0] + R.grip[1]/2, ln.y + ln.h/2);
      return h ? h.kind : null; })(),
    gripHitI2: (() => { const G = geom(), R = trkCtrlRects(2), ln = G.tracks[2];
      const h = trackCtrlHit(R.grip[0] + R.grip[1]/2, ln.y + ln.h/2);
      return h ? h.kind + ':' + h.i : null; })()
  })`);
  console.log('ADJ ' + adj);
  const ja = JSON.parse(adj);
  chk(ja.offAdj === true, '勾上「编辑」');
  chk(ja.gripHit === 'grip', '勾上后抓取点可命中');
  chk(ja.gripHitI2 === 'grip:2', '第 3 行也有自己的抓取点');

  // --- 副轨互换：把第 3 行（C）拖到第 2 行 ---
  const drag = async (fromI, toI) => {
    const p0 = await ev(`(() => { const G = geom(), R = trkCtrlRects(${fromI}), ln = G.tracks[${fromI}];
      const r = cv.getBoundingClientRect();
      return {x: r.left + R.grip[0] + R.grip[1]/2, y: r.top + ln.y + ln.h/2}; })()`);
    const p1 = await ev(`(() => { const G = geom(), ln = G.tracks[${toI}];
      const r = cv.getBoundingClientRect();
      return {y: r.top + ln.y + ln.h/2}; })()`);
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: p0.x, y: p0.y, button: 'left', clickCount: 1 });
    await sleep(60);
    const steps = 6;
    for (let k = 1; k <= steps; k++) {
      const yy = p0.y + (p1.y - p0.y) * k / steps;
      await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: p0.x, y: yy,
        button: 'left', buttons: 1 });
      await sleep(50);
    }
    const mid = await ev(`JSON.stringify({to: D.treorder && D.treorder.to, i: D.treorder && D.treorder.i,
      tip: cv.title})`);
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: p0.x, y: p1.y,
      button: 'left', clickCount: 1 });
    await sleep(500);
    return JSON.parse(mid);
  };

  const prePh1 = await ev(`+(phNow()).toFixed(2)`);
  const mvS = await ev(`D.tracks[2].name`);
  console.log('PREPH1 ' + prePh1);
  const mid1 = await drag(2, 1);
  console.log('MID1 ' + JSON.stringify(mid1));
  chk(mid1.i === 2 && mid1.to === 1, '拖动中落点算到第 2 行（指示线用）');
  chk(/第 2 位/.test(mid1.tip), '拖动中的提示写了将放到第几位');
  await sleep(600);
  const afterSwap = await ev(`(async () => {
    let r = {tracks: []};
    try { r = await (await fetch('/api/state?t=' + Date.now())).json(); } catch (e) {}
    return JSON.stringify({
      path: D.path, names: D.tracks.map(t=>t.name), cfm: window.__cfm.length,
      offAdj: D.offAdj, toast: window.__toast.slice(-1)[0], toasts: window.__toast.slice(-4),
      phn: +phNow().toFixed(2), vt: +(video.currentTime||0).toFixed(2),
      srvNames: (r.tracks||[]).map(t=>t.name), srvPaths: (r.tracks||[]).map(t=>t.path),
      err: window.__err
    }); })()`);
  console.log('SWAP ' + afterSwap);
  const js = JSON.parse(afterSwap);
  chk(js.cfm === 0, '副轨互换不弹确认框（主视频没变）');
  chk(js.path === j0.path, '副轨互换后主视频没动');
  chk(js.names[1] === mvS && js.names[0] === js.names[0] && js.names[2] !== mvS,
      '第 3 行「' + mvS + '」挪到第 2 位、第一视频没动 实际 ' + JSON.stringify(js.names));
  chk(/第一视频没变/.test((js.toasts || []).join('|')), '提示里说明第一视频没变');
  chk(Math.abs(js.phn - prePh1) < 2, '副轨互换后播放头没动（前 ' + prePh1 + ' → 后 ' + js.phn + '）');
  console.log('SWAP-SRV ' + JSON.stringify(js.srvNames) + ' paths ' + JSON.stringify(js.srvPaths));

  const diag = await ev(`(async () => {
    let r0 = {}, r = {tracks: []};
    try {
      r0 = await (await fetch('/api/state', {method:'POST',
         headers:{'Content-Type':'application/json'},
         body: JSON.stringify({path: D.path, tracks: tracksPayload()})})).json();
      await new Promise(s => setTimeout(s, 800));
      r = await (await fetch('/api/state?t=' + Date.now())).json();
    } catch (e) { r0 = {err: String(e)}; }
    return JSON.stringify({post: r0, srvNames: (r.tracks||[]).map(t=>t.name),
      local: D.tracks.map(t=>t.name), ph: D.ph, phn: +phNow().toFixed(2),
      vt: +(video.currentTime||0).toFixed(2), off0: OFF0()});
  })()`);
  console.log('DIAG ' + diag);

  // 等一下让前端把新顺序写回服务端（headless 后台标签的 setTimeout 会被节流到 ~1 s）
  await sleep(2500);
  const prePh = await ev(`JSON.stringify({phn: +phNow().toFixed(2), vt: +(video.currentTime||0).toFixed(2),
    names: D.tracks.map(t=>t.name)})`);
  console.log('PREPH ' + prePh);
  const jp = JSON.parse(prePh);

  // --- 主视频换人：把现在的第 3 行拖到第 1 位（不假设它是哪一部）---
  const mvInfo = await ev(`(() => { const t = D.tracks[2];
    return JSON.stringify({name: t.name, offset: +t.offset, dur: +t.dur,
      courtN: (t.courts||[]).length,
      cpx: (t.courts||[]).map(c => +c.court.netPx),
      autoN: (t.path === D.path ? (D.autoRaw||[]).length : 0)}); })()`);
  console.log('MV ' + mvInfo);
  const mv = JSON.parse(mvInfo);
  const mid2 = await drag(2, 0);
  console.log('MID2 ' + JSON.stringify(mid2));
  chk(mid2.to === 0, '落点是第 1 行');
  chk(/第一视频/.test(mid2.tip || ''), '落点提示说明会成为第一视频');
  for (let i = 0; i < 20; i++) await sleep(700);
  const afterMain = await ev(`JSON.stringify({
    path: D.path, name: D.name, names: D.tracks.map(t=>t.name),
    offset0: D.tracks[0].offset, courtN0: (D.tracks[0].courts||[]).length,
    cpx0: (D.tracks[0].courts||[]).map(c=>+c.court.netPx),
    man: (D.manEvents||[]).length, hits: (D.hits||[]).length,
    autoRaw: (D.autoRaw||[]).length,
    phn: +phNow().toFixed(2), vt: +(video.currentTime||0).toFixed(2),
    offAdj: D.offAdj, cfm: window.__cfm, toast: window.__toast.slice(-1)[0],
    toastAll: window.__toast.slice(-6),
    err: window.__err
  })`);
  console.log('MAIN ' + afterMain);
  const jm = JSON.parse(afterMain);
  chk(jm.name === mv.name, '拖动的那条（' + mv.name + '）成了第一视频');
  chk(JSON.stringify(jm.names) === JSON.stringify([mv.name].concat(jp.names.filter(n => n !== mv.name))),
      '轨道表把「' + mv.name + '」排到第一，其余顺序不变（原主视频没删）实际 ' + JSON.stringify(jm.names));
  chk(Math.abs(jm.offset0 - mv.offset) < 1e-6, '新主轨 offset 仍是它自己的 ' + mv.offset);
  chk(jm.courtN0 === mv.courtN && JSON.stringify(jm.cpx0) === JSON.stringify(mv.cpx),
      '它的 ' + mv.courtN + ' 条标定全保留 ' + JSON.stringify(jm.cpx0));
  const phWant = Math.max(mv.offset, Math.min(jp.phn, mv.offset + mv.dur));
  chk(Math.abs(jm.phn - phWant) < 2, '播放头仍停在原来的时间轴时刻（前 ' + jp.phn + ' → 期望 ' +
      phWant.toFixed(1) + '，实际 ' + jm.phn + '）');
  chk(jm.man === j0.man && jm.hits === j0.hits, '人标数量没变');
  chk(jm.offAdj === false, '换完主视频，「编辑」开关回到不勾（不跟项目走）');
  chk((jm.cfm || []).length === 1, '只弹了一次确认框');
  chk(/成为新的第一视频/.test((jm.cfm || [])[0] || ''), '确认框说明「成为新的第一视频」');
  chk(/时间轴时间/.test((jm.cfm || [])[0] || ''), '确认框说明人标按时间轴时间保留');
  chk(/机标/.test((jm.cfm || [])[0] || '') && /重新机标/.test((jm.cfm || [])[0] || ''),
      '确认框说明机标不跟过去、要重新机标');
  chk(/全部搬过来/.test((jm.cfm || [])[0] || ''), '确认框说明场地标定全部搬过来');
  chk(/第一视频/.test((jm.toastAll || []).join('|')), '结束提示写明现在的主视频（' +
      JSON.stringify((jm.toastAll || []).slice(-2)) + '）');
  chk((jm.err || []).length === 0, '运行时异常 0');

  const srv = await ev(`(async () => { const r = await (await fetch('/api/state')).json();
    return JSON.stringify({n: (r.tracks||[]).length, names: (r.tracks||[]).map(t=>t.name),
      courtN0: ((r.tracks||[])[0]||{}).courts ? r.tracks[0].courts.length : 0,
      autoHits: (r.auto_hits||[]).length}); })()`);
  console.log('SERVER ' + srv);
  const jv = JSON.parse(srv);
  chk(jv.n === 3 && jv.names[0] === mv.name, '服务端状态已落盘（' + mv.name + ' 排第 1）');
  chk(jv.courtN0 === mv.courtN, '服务端也是 ' + mv.courtN + ' 条标定');
  chk(jm.autoRaw === mv.autoN, '机标不跟过来：新主视频只有它自己的机标（' +
      mv.autoN + ' 条），原主视频的留守');
  chk(jv.autoHits === mv.autoN, '服务端机标也是它自己的 ' + mv.autoN + ' 条');

  console.log('\nPASS ' + ok.length + ' / FAIL ' + bad.length);
  chrome.kill();
  process.exit(bad.length ? 1 : 0);
})().catch(e => { console.log('ERR ' + e.message); chrome.kill(); process.exit(2); });
