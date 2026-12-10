// 8876 headless Chrome：删第一轨（副轨带 3 条标定）→ 3 条全保留、机标仍认最早那条
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT_HTTP = '8876';
const URL_ = 'http://127.0.0.1:' + PORT_HTTP + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\_t_court_ui3';
const PORT = 9372;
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
  // 等项目真正接上（打开项目要 probe 两部片子，网络盘/1080p 可能慢）
  let ready = false;
  for (let i = 0; i < 60; i++) {
    try { ready = await ev(`!!(typeof D !== 'undefined' && D && D.path && D.tracks && D.tracks.length)`); } catch (e) {}
    if (ready) break;
    await sleep(700);
  }
  console.log('READY ' + ready);
  await ev(`window.__err=[];window.addEventListener('error',e=>window.__err.push(String(e.message)));` +
           `window.__cfm='';window.confirm=(m)=>{window.__cfm=String(m);return true};` +
           `seekProject(40); 1`);
  await sleep(700);

  const before = await ev(`JSON.stringify({
    path: D.path, n: D.tracks.length, names: D.tracks.map(t=>t.name),
    courtN: D.tracks.map(t=>(t.courts||[]).length),
    cpx: D.tracks.map(t=>(t.courts||[]).map(c=>+c.court.netPx)),
    man: (D.manEvents||[]).length
  })`);
  console.log('BEFORE ' + before);

  const pt = await ev(`(() => {
    const G = geom(); const r = cv.getBoundingClientRect();
    const R = trkCtrlRects(0); const ln = G.tracks[0];
    return {x: r.left + R.del[0] + R.del[1]/2, y: r.top + ln.y + ln.h/2};
  })()`);
  console.log('CLICK ' + JSON.stringify(pt));
  for (const type of ['mousePressed', 'mouseReleased']) {
    await send('Input.dispatchMouseEvent', { type, x: pt.x, y: pt.y, button: 'left', clickCount: 1 });
    await sleep(60);
  }
  for (let i = 0; i < 24; i++) { await sleep(700); }

  const after = await ev(`JSON.stringify({
    path: D.path, n: D.tracks.length, names: D.tracks.map(t=>t.name),
    offs: D.tracks.map(t=>t.offset),
    courtN: (D.tracks[0].courts||[]).length,
    cts: (D.tracks[0].courts||[]).map(c=>c.t),
    cpx: (D.tracks[0].courts||[]).map(c=>+c.court.netPx),
    pickK: D.courtPick && D.courtPick.k,
    curNpx: +(courtData.netPx||0),
    at65: +(((courtOfTrackAt(D.tracks[0],65))||{}).netPx||0),
    at10: +(((courtOfTrackAt(D.tracks[0],10))||{}).netPx||0),
    man: (D.manEvents||[]).length, autoRaw: (D.autoRaw||[]).length,
    phn: +(phNow()).toFixed(2), vt: +(video.currentTime||0).toFixed(2),
    cfm: window.__cfm, err: window.__err
  })`);
  console.log('AFTER ' + after);

  const menu2 = await ev(`(() => {
    const tr = D.tracks[0];
    openTrackMenu(0, xT((+tr.offset||0) + 60), (+tr.offset||0) + 60, 40, 40);
    const t = document.getElementById('menu').innerText;
    document.getElementById('menu').style.display = 'none';
    return t;
  })()`);
  console.log('MENU2 ' + JSON.stringify(menu2));
  const menu1 = await ev(`(() => {
    const tr = D.tracks[0];
    openTrackMenu(0, xT((+tr.offset||0) + 0), (+tr.offset||0) + 0, 40, 40);
    const t = document.getElementById('menu').innerText;
    document.getElementById('menu').style.display = 'none';
    return t;
  })()`);
  console.log('MENU1 ' + JSON.stringify(menu1));

  const addT = await ev(`(() => {
    const seen = []; const oldT = window.toast;
    window.toast = (s, ms) => { seen.push(String(s)); try { return oldT && oldT(s, ms); } catch(e){} };
    let opened = false;
    try { addCourtAt(0, 100); opened = !!(courtDraft && courtDraft.i === 0 && courtDraft.k === -1); }
    catch(e){ seen.push('THROW ' + e.message); }
    try { courtCancel(true); } catch(e){}
    window.toast = oldT;
    return JSON.stringify({opened, seen});
  })()`);
  console.log('ADDT ' + addT);

  const j1 = JSON.parse(before), j2 = JSON.parse(after), j3 = JSON.parse(addT);
  const ok = [], bad = [];
  const chk = (c, msg) => (c ? ok : bad).push(msg);
  chk(j1.courtN[1] === 3 && JSON.stringify(j1.cpx[1]) === '[101,102,103]', '删之前副轨就有 3 条标定');
  chk(/pilot3min/.test(j2.path), 'D.path 换成 pilot3min');
  chk(j2.n === 1 && j2.names[0] === 'pilot3min.mp4', '轨道只剩 1 条');
  chk(Math.abs(j2.offs[0] - 7.0) < 1e-6, '新主轨 offset 仍是 7.0');
  chk(j2.courtN === 3, '前端保留了 3 条标定（不被截断）实际 ' + j2.courtN);
  chk(JSON.stringify(j2.cts) === '[0,60,120]' && JSON.stringify(j2.cpx) === '[101,102,103]',
      '3 条标定的时间/内容都没变 ' + JSON.stringify(j2.cts) + JSON.stringify(j2.cpx));
  chk(j2.pickK === 0 && Math.abs(j2.curNpx - 101) < 1e-6, '当前生效 / 机标用第一条 101（net_px=' + j2.curNpx + '）');
  chk(Math.abs(j2.at10 - 101) < 1e-6, '裁剪 @本地 10 s 用第 1 条（101）');
  chk(Math.abs(j2.at65 - 102) < 1e-6, '裁剪 @本地 65 s 用第 2 条（102）→ 多标定对裁剪有效');
  chk(/全部搬过来/.test(j2.cfm) && /机标只认第一个/.test(j2.cfm), '确认框说明了「全部搬过来 + 机标只认第一个」');
  chk(j2.autoRaw === 0, '机标不跟过来');
  chk((j2.err || []).length === 0, '运行时异常 0');
  chk(/机标不认这条/.test(menu2), '第 2 条旗子的右键菜单标注「机标不认这条」');
  chk(/机标用的那条/.test(menu1), '第 1 条旗子的右键菜单标注「就是机标用的那条」');
  chk(j3.opened === true, '主轨允许再加一条标定（不再被拒）');
  chk((j3.seen[0] || '').indexOf('最早') >= 0, '加标定时提示「机标只认最早那条」');
  console.log('PASS ' + ok.length + ' / FAIL ' + bad.length);
  for (const m of ok) console.log('  ok   ' + m);
  for (const m of bad) console.log('  FAIL ' + m);

  const back = await ev(`(async () => { const r = await (await fetch('/api/state')).json();
    return JSON.stringify({n: r.tracks.length, courtN: (r.tracks[0].courts||[]).length,
      cpx: (r.tracks[0].courts||[]).map(c=>+c.court.net_px),
      stNpx: +((r.court||{}).net_px||0)}); })()`);
  console.log('SERVER ' + back);
  const bj = JSON.parse(back);
  const ok2 = bj.courtN === 3 && bj.stNpx === 101;
  console.log(ok2 ? 'SERVER OK' : 'SERVER BAD');
  chrome.kill();
  process.exit((bad.length || !ok2) ? 1 : 0);
})().catch(e => { console.log('ERR ' + e.message); chrome.kill(); process.exit(2); });
