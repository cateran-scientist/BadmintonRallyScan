// 复查：列表时间、负长度修复、<5s 过滤、自动跟随
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_chk6';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9362', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
async function ev(e) {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
}
(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9362/json/list')).json();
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
  await send('Runtime.enable'); await send('Page.enable');
  await sleep(5000);

  console.log('人工原始前 3:', JSON.stringify(await ev(`D.manual.slice(0,3)`)));
  console.log('列表前 4:', JSON.stringify(await ev(`effectiveRallies().slice(0,4).map(g => [g.src, +g.start.toFixed(2), +g.end.toFixed(2), +g.duration.toFixed(2)])`)));

  // useManual 打开
  console.log('\nuseManual=1:');
  console.log(JSON.stringify(await ev(`(() => {
    D.useManual = true; const rs = effectiveRallies();
    const bad = rs.filter(g => g.end - g.start <= 0).length;
    const ov = rs.filter((g,i) => i && rs[i-1].end > g.start + 1e-6).length;
    return {n: rs.length, bad, overlap: ov, first3: rs.slice(0,3).map(g => [g.src, +g.start.toFixed(2), +g.end.toFixed(2)])};
  })()`)));
  console.log('skipShort:', JSON.stringify(await ev(`(() => {
    D.skipShort = true; const n1 = effectiveRallies().length, h = D.hiddenShort;
    D.skipShort = false; const n0 = effectiveRallies().length; D.useManual = false;
    return {all: n0, few: n1, hidden: h};
  })()`)));

  // 自动跟随：竖屏更窄，看边界
  console.log('\n跟随:', JSON.stringify(await ev(`(() => {
    D.span = 30; D.view0 = 100; D.viewAuto = true;
    return {v0: D.view0, span: D.span};
  })()`)));
  await ev(`video.currentTime = 150; 1`);
  await sleep(600);
  console.log('  红线 150:', JSON.stringify(await ev(`({v0:+D.view0.toFixed(1), inside: video.currentTime<=D.view0+D.span && video.currentTime>=D.view0})`)));

  const shot = await send('Page.captureScreenshot', {});
  require('fs').writeFileSync('sig/chk2_ui.png', Buffer.from(shot.data, 'base64'));
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
