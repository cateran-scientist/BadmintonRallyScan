// 验证「用户改播放位置 → 机标切到新位置继续扫」的前端行为
// 1) 拖进度条（改 video.currentTime）→ 服务端作业起点跟着变
// 2) 画面跟随检测进度（内部定位）→ 不应触发重定向
// 3) 按方向键跳下一个回合 → 应触发重定向
// 4) 页面无异常
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_retarget';
const BASE = 'http://127.0.0.1:8816';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9377', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--mute-audio', '--hide-scrollbars',
  '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
const st = async () => (await (await fetch(BASE + '/api/detect/status')).json());

(async () => {
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9377/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8816'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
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
  for (let i = 0; i < 60; i++) { if (await ev('!!(D.path && D.duration)').catch(() => false)) break; await sleep(400); }
  console.log('视频:', await ev('D.name'), '时长', await ev('D.duration'));

  // 从页面里起一次后台机标（跟真实使用一致：播放时自动起扫）
  await ev('startDetect({bg:true}); 1');
  await sleep(4000);
  let s = await st();
  console.log('起扫后   : 服务端起点=%s 处理到=%s  gen=%s 页面follow=%s',
    s.start.toFixed(1), s.processed.toFixed(1), s.gen, await ev('D.follow'));
  const gen0 = s.gen;

  // ① 用户拖进度条到 250s
  await ev('video.currentTime = 250; 1');
  await sleep(3000);
  s = await st();
  console.log('拖到250s : 服务端起点=%s 处理到=%s  gen=%s 页面follow=%s 画面位置=%s',
    s.start.toFixed(1), s.processed.toFixed(1), s.gen, await ev('D.follow'),
    (await ev('video.currentTime')).toFixed(1));
  const ok1 = Math.abs(s.start - 250) < 2 && s.gen !== gen0 && (await ev('D.follow')) === false;

  // ② 内部定位（画面跟随检测进度）不应触发重定向
  await ev('followSeek(300); 1');
  await sleep(2500);
  s = await st();
  console.log('内部定位 : 服务端起点=%s 处理到=%s  gen=%s 画面位置=%s',
    s.start.toFixed(1), s.processed.toFixed(1), s.gen, (await ev('video.currentTime')).toFixed(1));
  const ok2 = Math.abs(s.start - 250) < 2 && s.gen === gen0 + 1;

  // ③ 按方向键跳下一个回合
  await ev('D.skipIdle = true; navStep(1); 1');
  await sleep(3000);
  s = await st();
  console.log('方向键后 : 服务端起点=%s 处理到=%s  gen=%s 画面位置=%s',
    s.start.toFixed(1), s.processed.toFixed(1), s.gen, (await ev('video.currentTime')).toFixed(1));
  const ok3 = s.gen === gen0 + 2 && Math.abs(s.start - (await ev('video.currentTime'))) < 2;

  // ④ 机标曲线还在更新（增量计数没被搞坏）
  await sleep(2500);
  const curve = await ev('({hits: D.hits.length, motion: D.motion.length, seen: D.seen.hit, auto: D.auto.length})');
  console.log('前端状态 :', JSON.stringify(curve));
  const ok4 = curve.hits > 0 && curve.auto > 0;

  console.log('页面异常:', errs.length ? errs : '无');
  console.log('\n结论: ' + ([
    ['① 拖进度条 → 机标切到 250s', ok1],
    ['② 内部定位 → 不触发重定向', ok2],
    ['③ 方向键跳回合 → 机标跟着切', ok3],
    ['④ 机标曲线/回合继续产出', ok4],
    ['⑤ 页面无异常', errs.length === 0]
  ].map(([n, g]) => (g ? '  ✔ ' : '  ✘ ') + n).join('\n')));
  await fetch(BASE + '/api/detect/stop', { method: 'POST' });
  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
