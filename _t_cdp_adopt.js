// 在真实服务 8766 上验证：页面加载后能接管服务端在跑的机标作业、按钮可见
// （不点「终止」，免得打断用户正在跑的检测）
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_adopt_real';
const BASE = 'http://127.0.0.1:8766';
const CDP_PORT = '9391';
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
  const s0 = await (await fetch(BASE + '/api/detect/status')).json();
  console.log('服务端作业 running=%s processed=%s', s0.running, s0.processed);
  check('服务端有机标作业在跑', s0.running === true);

  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--hide-scrollbars', '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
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
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); }
  };
  const errs = [];
  await send('Runtime.enable'); await send('Page.enable');
  ws.addEventListener('message', e => {
    const m = JSON.parse(e.data);
    if (m.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(m.params).slice(0, 200));
  });
  for (let i = 0; i < 90; i++) { if (await ev('!!(D.path && D.duration)').catch(() => false)) break; await sleep(400); }
  console.log('页面视频:', await ev('D.name'));
  await sleep(2000);
  check('页面接管了服务端作业', await ev('!!(D.det && D.det.running)'),
        await ev('(document.getElementById("progText")||{}).textContent || ""'));
  check('「暂停」按钮可见', await ev('document.getElementById("pauseBtn").offsetParent !== null'));
  check('「终止」按钮可见', await ev('document.getElementById("stopBtn").offsetParent !== null'));
  check('进度文字有内容', /\d/.test(await ev('(document.getElementById("progText")||{}).textContent || ""')),
        await ev('(document.getElementById("progText")||{}).textContent || ""'));
  await ev(`document.getElementById('openBtn').click()`);
  await sleep(500);
  const toast = await ev('(document.getElementById("toast")||{}).textContent || ""');
  check('点「打开视频」给出可操作提示', /终止/.test(toast), toast);
  check('提示之后「终止」按钮仍在', await ev('document.getElementById("stopBtn").offsetParent !== null'));
  console.log(errs.length ? ('页面异常: ' + errs.join(' | ')) : '页面无异常');
  check('页面无 JS 异常', errs.length === 0);
  console.log('\n通过 %d / 失败 %d', ok, bad);
  chrome.kill();
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error('测试出错:', e); try { chrome && chrome.kill(); } catch (_) {} process.exit(2); });
