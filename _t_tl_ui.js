// 时间轴改动验收：两个勾选框已去掉、机标击球（画面）常显、所有轨道等高
// 用法：PORT=8856 venv/Scripts/python.exe _dev_serve_test.py 起服务后 node _t_tl_ui.js
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_tl_ui';
const BASE = process.env.BASE || 'http://127.0.0.1:8856';
const CDP_PORT = process.env.CDP_PORT || '9396';
const VIDEO = process.env.VIDEO || 'P:\\tracknet\\annot.mp4';
const OUT = 'P:\\tracknet\\.screenshots\\tl_compact.png';
let chrome = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
let ok = 0, bad = 0;
const check = (name, cond, extra) => {
  if (cond) { ok++; console.log('  [PASS] ' + name + (extra ? '  ' + extra : '')); }
  else { bad++; console.log('  [FAIL] ' + name + (extra ? '  ' + extra : '')); }
};

(async () => {
  await fetch(BASE + '/api/open', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: VIDEO }) });
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--hide-scrollbars', '--autoplay-policy=no-user-gesture-required',
    '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(BASE.split(':')[2]));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  if (!ws) throw new Error('连不上 Chrome 调试端口');
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = m => {
    const d = JSON.parse(m.data);
    if (d.id && pend.has(d.id)) { const p = pend.get(d.id); pend.delete(d.id);
      d.error ? p.rej(new Error(JSON.stringify(d.error))) : p.res(d.result); }
  };
  await send('Runtime.enable');
  await send('Page.enable');
  const errs = [];
  ws.addEventListener('message', m => {
    const d = JSON.parse(m.data);
    if (d.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(d.params).slice(0, 300));
  });
  await sleep(3500);      // 等打开视频 + /api/vhit 回读
  for (let i = 0; i < 60; i++) {
    if (await ev('!!(D.path && D.duration)').catch(() => false)) break;
    await sleep(300);
  }
  await sleep(800);       // 再等一下 /api/vhit

  const g = await ev('JSON.stringify(geom())');
  console.log('geom =', g);
  check('没有「显示信号轨道」勾选框', await ev('!document.getElementById("showSig")'));
  check('没有「机标击球（画面）」勾选框', await ev('!document.getElementById("showVhit")'));
  check('时间轴无 JS 异常', errs.length === 0, errs.join(' | '));

  const info = await ev(`(() => {
    const G = geom();
    const lanes = ['man','alg','mhit','ahit','aud','land','vhit'];
    return JSON.stringify({
      h: lanes.map(k => G[k].h),
      axis: G.axis,
      cvCssH: getComputedStyle(cv).height,
      cvH: H,
      vscore: D.vscore.length,
      vevents: D.vevents.length,
      hits: D.hits.length
    });
  })()`);
  console.log('layout =', info);
  const L = JSON.parse(info);
  check('人标回合高度=14', L.h[0] === 14, 'h=' + L.h[0]);
  check('机标回合高度=14', L.h[1] === 14, 'h=' + L.h[1]);
  check('所有轨道高度一致(除画面曲线)', L.h.slice(0, 6).every(v => v === 14), L.h.slice(0, 6).join(','));
  check('画布高度够装下轴', L.axis + 20 <= L.cvH, 'axis=' + L.axis + ' H=' + L.cvH);
  check('画面轨道有数据且常显', L.vscore > 0, 'n_pt=' + L.vscore + ' n_event=' + L.vevents);

  // 截图：整个时间轴区域
  const box = await ev(`(() => { const r = $('tlbox').getBoundingClientRect();
    return JSON.stringify({x:r.x,y:r.y,width:r.width,height:r.height}); })()`);
  const b = JSON.parse(box);
  const shot = await send('Page.captureScreenshot', { format: 'png',
    clip: { x: Math.round(b.x), y: Math.round(b.y), width: Math.round(b.width), height: Math.round(b.height), scale: 1 } });
  fs.writeFileSync(OUT, Buffer.from(shot.data, 'base64'));
  console.log('截图 →', OUT);
  console.log('\\n结果: ' + ok + ' 通过 / ' + bad + ' 失败');
  ws.close(); chrome.kill();
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error('ERROR', e.message); if (chrome) chrome.kill(); process.exit(1); });
