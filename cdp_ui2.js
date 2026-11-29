// 检查：标签常驻 / 下拉框选项配色 / 各处改名
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_ui2';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9372', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--hide-scrollbars', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(e) {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
}
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9372/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8766'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
  };
  const errs = [];
  await send('Runtime.enable'); await send('Page.enable');
  ws.addEventListener('message', e => {
    const m = JSON.parse(e.data);
    if (m.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(m.params).slice(0, 250));
  });

  // 等视频与状态恢复
  for (let i = 0; i < 40; i++) {
    const ok = await ev(`!!(D.path && D.duration && listSorted().length)`).catch(() => false);
    if (ok) break;
    await sleep(400);
  }
  await sleep(1200);

  console.log('--- 文案 ---');
  console.log(JSON.stringify(await ev(`({
    markBtn: $('markBtn').textContent,
    hitGrp: $('hitBtn').closest('.grp').querySelector('.name').textContent,
    hitBtn: $('hitBtn').textContent,
    detGrp: $('detectBtn').closest('.grp').querySelector('.name').textContent,
    detBtn: $('detectBtn').textContent,
    legend: [...document.querySelectorAll('#tlhead>span')].map(s => s.textContent.trim()).filter(t => t && !t.includes('检测进度')),
    checkboxes: [...document.querySelectorAll('#tlhead label')].map(l => l.textContent.trim()),
    markTip: $('markTip').textContent,
    listEmpty: $('listEmpty') ? $('listEmpty').textContent : null
  })`), null, 1));

  console.log('--- 下拉框 ---');
  console.log(JSON.stringify(await ev(`(() => {
    const sel = $('speed'), op = sel.options[2];
    const cs = getComputedStyle(op);
    return {selColor:getComputedStyle(sel).color, selScheme:getComputedStyle(sel).colorScheme,
            optColor:cs.color, optBg:cs.backgroundColor, optText:op.textContent,
            cssRule:[...document.styleSheets[0].cssRules].filter(r=>r.selectorText&&r.selectorText.includes('option')).map(r=>r.cssText)};
  })()`), null, 1));

  console.log('--- 标签常驻：不在回合里 ---');
  const rally = await ev(`(() => { const g = effectiveRallies()[0]; return {s:+g.start.toFixed(2), e:+g.end.toFixed(2)}; })()`);
  // 找一个肯定不在回合里的时刻
  const idleT = await ev(`(() => {
    const rs = effectiveRallies();
    let t = 5;
    for (const g of rs){ if (g.start - t > 4) return +(t + 1).toFixed(2); t = g.end + 1; }
    return 0.5;
  })()`);
  await ev(`video.pause(); video.currentTime = ${idleT}; 1`);
  await sleep(500);
  console.log('  idle t=' + idleT, JSON.stringify(await ev(`(() => {
    const lv = $('lives'), m = $('liveMan'), a = $('liveAuto');
    const im = m.querySelector('.ico').getBoundingClientRect(), ia = a.querySelector('.ico').getBoundingClientRect();
    return {livesDisplay:getComputedStyle(lv).display,
      manDisplay:getComputedStyle(m).display, manOn:m.classList.contains('on'),
      manBg:getComputedStyle(m).backgroundColor, manTxtOpacity:getComputedStyle(m.querySelector('.txt')).opacity,
      manIcon:{w:+im.width.toFixed(1),h:+im.height.toFixed(1),op:getComputedStyle(m.querySelector('.ico')).opacity},
      autoDisplay:getComputedStyle(a).display, autoOn:a.classList.contains('on'),
      autoBg:getComputedStyle(a).backgroundColor, autoTxtOpacity:getComputedStyle(a.querySelector('.txt')).opacity,
      autoIcon:{w:+ia.width.toFixed(1),h:+ia.height.toFixed(1)},
      overlap: !(im.bottom <= ia.top || ia.bottom <= im.top)};
  })()`), null, 1));

  console.log('--- 标签常驻：回合里 ---');
  const mid = +(((rally.s + rally.e) / 2).toFixed(2));
  await ev(`video.currentTime = ${mid}; 1`);
  await sleep(600);
  console.log('  t=' + mid, JSON.stringify(await ev(`(() => {
    const m = $('liveMan'), a = $('liveAuto');
    return {manOn:m.classList.contains('on'), manBg:getComputedStyle(m).backgroundColor,
      manTxtOpacity:getComputedStyle(m.querySelector('.txt')).opacity, manTxt:m.querySelector('.txt').textContent,
      autoOn:a.classList.contains('on'), autoBg:getComputedStyle(a).backgroundColor,
      autoTxtOpacity:getComputedStyle(a.querySelector('.txt')).opacity,
      racketSlots:[getComputedStyle($('manRacket')).opacity, getComputedStyle($('autoRacket')).opacity]};
  })()`), null, 1));

  console.log('--- 重载后无视频时是否隐藏（另开空白上下文无法测，改为检查 CSS 默认值） ---');
  console.log('  #lives 默认 display:', await ev(`(() => { const d=document.createElement('div'); d.innerHTML='<div id="lives"></div>'; return getComputedStyle(document.querySelector('#lives')).display })()`));

  // 截图
  await ev(`video.currentTime = ${mid}; 1`);
  await sleep(600);
  const shot = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/sig/ui2.png', Buffer.from(shot.data, 'base64'));
  console.log('截图: sig/ui2.png');
  console.log('页面异常:', errs.length ? errs : '无');
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
