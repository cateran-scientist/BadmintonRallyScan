// 排版对比：新算法（统一缩放）vs 旧算法（等分格子 contain）
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const PORT = 8867;
const URL_ = 'http://127.0.0.1:' + PORT + '/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mt_lay';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9353',
  '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', '--mute-audio',
  '--window-size=1120,900', URL_], { stdio: 'ignore' });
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

(async () => {
  for (let i = 0; i < 60; i++){
    try {
      const l = await (await fetch('http://127.0.0.1:9353/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes(':' + PORT));
      if (p){ ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)){
      const p = pending.get(m.id); pending.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result);
    } else if (m.method === 'Runtime.exceptionThrown'){
      errs.push(m.params.exceptionDetails.text);
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(6000);

  const out = await ev(`(async () => {
    if (!D.path) return {err: 'no path'};
    D.tracks.forEach(t => { t.on = true; });
    D.layoutLock = null;
    try { seekProject(600); } catch (e) { return {err: 'seek ' + e.message}; }
    await new Promise(r => setTimeout(r, 1200));
    const diag0 = {stage: [document.getElementById('stage').clientWidth,
                           document.getElementById('stage').clientHeight],
                   tracks: D.tracks.length, trackCell: D.trackCell.length,
                   area: D.layoutArea || null, cols: D.layoutCols || null};
    try { applyLayout(); } catch (e) { return {err: 'layout ' + e.message, diag0}; }
    await new Promise(r => setTimeout(r, 400));
    if (!D.layoutArea) return {err: 'still no layoutArea', diag0};

    const {aw, ah} = D.layoutArea;
    const parts = D.layoutParts;
    const asp = parts.map(p => +trackAspect(p.tr, phNow()).toFixed(4));

    // 旧算法复算（等分格子 + 各自 contain）
    function oldPick(n, aw2, ah2, A){
      let best = null;
      for (let cols = 1; cols <= n; cols++){
        const rows = Math.ceil(n / cols);
        const cw = Math.floor(aw2 / cols), ch = Math.floor(ah2 / rows);
        if (cw < 40 || ch < 40) continue;
        let area = 0;
        for (let i = 0; i < n; i++){
          const a = A[i] || 16 / 9;
          area += Math.min(cw, ch * a) * Math.min(ch, cw / a);
        }
        if (!best || area > best.area) best = {cols, rows, cw, ch, area};
      }
      const cells = [];
      for (let i = 0; i < n; i++)
        cells.push([(i % best.cols) * best.cw, Math.floor(i / best.cols) * best.ch, best.cw, best.ch]);
      return cells;
    }
    const oldCells = oldPick(parts.length, aw, ah, asp);

    // 实际落到 DOM 上的画面矩形（去掉裁剪后的可见尺寸）
    const real = parts.map((p, k) => {
      const el = p.i === 0 ? video : document.getElementById('mtracks').children[p.i - 1];
      const r = el.getBoundingClientRect();
      const ins = (D.trackCell[p.i] || {}).inset || [0,0,0,0];
      const crop = D.trackCell[p.i] && D.trackCell[p.i].crop;
      const a = asp[k];
      // 可见部分 = 元素矩形 ∩ 格子；按比例算可见宽高
      const visW = Math.min(r.width, (crop ? crop.w : 1) * r.width) ;
      return {i: p.i, name: p.tr.name.slice(0, 18),
              disp: el.style.display,
              px: [+r.width.toFixed(1), +r.height.toFixed(1)],
              top: +r.top.toFixed(1), left: +r.left.toFixed(1),
              inset: ins.map(v => +v.toFixed(1))};
    });
    // 在用户截图的窗口比例下（以及几种常见尺寸）逐档比较
    const fit = (cells, k, ar) => {
      const cw = cells[k][2], ch = cells[k][3];
      const w = Math.min(cw, ch * ar);
      return [Math.round(w), Math.round(w / ar)];
    };
    const cases = [[1069, 380], [1336, 317], [1600, 700], [900, 500]];
    const cmp = [];
    for (const [w2, h2] of cases){
      for (const a of [[1.583, 0.570], [1.692, 1.778], [1.692, 0.5625]]){
        const nl = pickLayout(2, w2, h2, a);
        const ol = oldPick(2, w2, h2, a);
        cmp.push({box: [w2, h2], asp: a,
          new2: [fit(nl.cells, 0, a[0]), fit(nl.cells, 1, a[1])],
          old2: [fit(ol, 0, a[0]), fit(ol, 1, a[1])]});
      }
    }
    return {aw, ah, cols: D.layoutCols, asp,
            new: D.layoutCells.map(c => c.map(v => Math.round(v))),
            old: oldCells.map(c => c.map(v => Math.round(v))),
            real, stage: [document.getElementById('stage').clientWidth,
                          document.getElementById('stage').clientHeight],
            win: [innerWidth, innerHeight], cmp};
  })()`);
  console.log(JSON.stringify(out, null, 1));

  // 截图
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('sig/mt_layout.png', Buffer.from(shot.data, 'base64'));
  console.log('errors', errs.length, errs.slice(0, 3));
  chrome.kill();
  process.exit(0);
})();
