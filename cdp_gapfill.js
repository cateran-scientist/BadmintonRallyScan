// 端到端验证「缺口驱动的机标」（前端行为）
// 1) 播放 → 机标从播放头右边开始（红线右侧）
// 2) 用户改播放位置 → **不会**立刻整体重扫（作业代号不变）
// 3) 观察窗（播放头后面 0~30s）里有缺口 → 服务端自动切到那个缺口
// 4) 前端持续轮询、曲线/回合继续产出、页面无异常
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_gapfill';
const BASE = process.env.BASE || 'http://127.0.0.1:8848';
const CDP_PORT = process.env.CDP_PORT || '9388';
const CLIP = process.env.CLIP ||
  'C:\\Users\\guoxi\\AppData\\Local\\Temp\\tracknet_gaptest\\clip120.mp4';
let chrome = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 500));
  return r.result.value;
};
const st = async () => (await (await fetch(BASE + '/api/detect/status')).json());
let ok = 0, bad = 0;
const check = (name, cond, extra) => {
  if (cond) { ok++; console.log('  [PASS] ' + name + (extra ? '  ' + extra : '')); }
  else { bad++; console.log('  [FAIL] ' + name + (extra ? '  ' + extra : '')); }
};

(async () => {
  // 先把测试视频打开、清空机标覆盖账本，再开浏览器（页面一进来就有视频）
  await fetch(BASE + '/api/open', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: CLIP }) });
  await fetch(BASE + '/api/auto/clear', { method: 'POST' });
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
  for (let i = 0; i < 80; i++) { if (await ev('!!(D.path && D.duration)').catch(() => false)) break; await sleep(400); }
  console.log('视频:', await ev('D.name'), '时长', await ev('D.duration'));

  // ---- ① 播放 → 机标从播放头右边开始 ----
  console.log('\n[1] 播放 → 机标应从播放头右边开始');
  await ev('video.currentTime = 8; 1');
  await sleep(300);
  await ev('video.play(); 1');
  let s = await st();
  for (let i = 0; i < 40 && !s.running; i++) { await sleep(300); s = await st(); }
  check('机标已启动', s.running === true, 'gen=' + s.gen);
  const gen0 = s.gen, start0 = s.start;
  check('起点≈播放头右边', Math.abs(start0 - 8) < 2.5, 'start=' + start0);
  let pageRunning = false;
  for (let i = 0; i < 20; i++) {
    if (await ev('!!(D.det && D.det.running)').catch(() => false)) { pageRunning = true; break; }
    await sleep(200);
  }
  check('前端识别到机标在跑', pageRunning);

  // ---- ② 用户改播放位置 → 不立刻整体重扫 ----
  console.log('\n[2] 用户把播放位置改到 60s → 观察窗 [60,90] 没数据 → 机标切过去');
  await ev('video.currentTime = 60; 1');
  let sw2 = false, s2b = s;
  for (let i = 0; i < 30; i++) { await sleep(300); s2b = await st(); if (s2b.gen !== gen0) { sw2 = true; break; } }
  check('作业已切到窗口缺口（代号变了）', sw2, 'gen ' + gen0 + ' → ' + s2b.gen);
  check('新作业起点≈新的播放头', sw2 && Math.abs(s2b.start - 60) < 3, 'start=' + s2b.start);
  check('画面交给用户（不再被检测进度拖走）', (await ev('D.follow')) === false);

  // ---- ③ 观察窗里有缺口 → 服务端切过去 ----
  console.log('\n[3] 把播放位置跳回 1s → 窗口里有缺口 → 服务端应切到那个缺口');
  const gen1 = s2b.gen;
  await ev('video.currentTime = 1; 1');
  let switched = false, s3 = s2b;
  for (let i = 0; i < 40; i++) { await sleep(300); s3 = await st(); if (s3.gen !== gen1) { switched = true; break; } }
  check('作业已切到新缺口（代号变了）', switched, 'gen ' + gen1 + ' → ' + s3.gen);
  check('新作业起点回到缺口起点附近', switched && s3.start <= 3.0, 'start=' + s3.start);

  // ---- ④ 反乒乓：窗口补上后作业代号要保持稳定 ----
  console.log('\n[4] 反乒乓：窗口补上后作业代号要稳定');
  const gens = [];
  for (let i = 0; i < 12; i++) { await sleep(500); gens.push((await st()).gen); }
  const uniq = [...new Set(gens)];
  check('6 秒内换作业次数很少（不乒乓）', uniq.length <= 3,
        '换了 ' + (uniq.length - 1) + ' 次 gen=' + uniq.join(','));

  // ---- ⑤ 前端曲线/回合继续产出 ----
  console.log('\n[5] 前端增量与页面状态');
  await sleep(4000);
  const curve = await ev('({hits: D.hits.length, motion: D.motion.length, seen: D.seen.hit, auto: D.auto.length, covered: D.covered, gaps: D.gaps.length})');
  console.log('  前端状态:', JSON.stringify(curve));
  check('信号曲线在更新', curve.hits > 0 || curve.motion > 0, JSON.stringify(curve));
  check('覆盖率在涨', curve.covered > 0, 'covered=' + curve.covered);
  check('缺口数可见', typeof curve.gaps === 'number');
  check('页面无异常', errs.length === 0, errs.length ? errs.join(' | ') : '');

  console.log('\n结果：' + ok + ' 通过 / ' + bad + ' 失败');
  await fetch(BASE + '/api/detect/stop', { method: 'POST' });
  chrome.kill(); process.exit(bad ? 1 : 0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
