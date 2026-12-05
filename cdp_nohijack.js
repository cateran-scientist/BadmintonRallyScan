// 端到端验证「机标不许劫持播放」
// 1) 清除机标 → 从头播放 → 自动机标开始，但**播放头不被拽到扫描进度**
// 2) 用户点暂停 → 画面立刻交还用户（不再被 followSeek 拖着走）
// 3) 后台缺口补扫的作业标记为 foreground=false（前端据此拒绝跟随）
// 4) 页面无 JS 异常
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_nohijack';
const BASE = process.env.BASE || 'http://127.0.0.1:8848';
const CDP_PORT = process.env.CDP_PORT || '9392';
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
    if (m.id && pend.has(m.id)) {
      const p = pend.get(m.id); pend.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result);
    }
  };
  const errs = [];
  await send('Runtime.enable'); await send('Page.enable');
  ws.addEventListener('message', e => {
    const m = JSON.parse(e.data);
    if (m.method === 'Runtime.exceptionThrown') errs.push(JSON.stringify(m.params).slice(0, 300));
  });
  for (let i = 0; i < 80; i++) { if (await ev('!!(D.path && D.duration)').catch(() => false)) break; await sleep(400); }
  // 等视频元素真正拿到时间轴（readyState>=1），否则 currentTime 是 NaN
  for (let i = 0; i < 100; i++) {
    if (await ev('video.readyState >= 1 && isFinite(video.currentTime)').catch(() => false)) break;
    await sleep(400);
  }
  console.log('视频:', await ev('D.name'), '时长', await ev('D.duration'),
              'readyState=' + await ev('video.readyState'));
  console.log('  诊断: src=' + String(await ev('video.currentSrc')).slice(0, 80),
              'curT=' + await ev('String(video.currentTime)'),
              'dur=' + await ev('String(video.duration)'),
              'err=' + await ev('video.error ? video.error.code : 0'));

  console.log('\n[1] 清除机标后，D.follow 必须是 false');
  await ev("document.getElementById('clearAutoBtn').click()");
  await sleep(600);
  check('D.follow = false', (await ev('D.follow')) === false, 'follow=' + await ev('D.follow'));

  console.log('\n[2] 从头播放 → 自动机标起来，但播放头不被拽走');
  // hook followSeek：直接统计「程序主动把播放头拉到扫描进度」被调了几次。
  // 这是最锐利的判据 —— 不依赖 seek 是否真的落地。
  await ev("window.__followCalls = 0; const _fs = window.followSeek; " +
           "window.followSeek = function(t){ window.__followCalls++; return _fs.apply(this, arguments); }; 1");
  // 先把播放头归零并等 seek 落定（这一步会触发 onUserSeek → 清掉 D.follow），
  // 然后再把 D.follow 强制打开 —— 模拟「旧代码里清除按钮把 follow 设成 true」的形态。
  await ev('video.currentTime = 0');
  await sleep(800);
  await ev('D.follow = true');
  await ev('video.play()');
  await sleep(1500);
  // 等到机标真的在跑
  let s = null;
  for (let i = 0; i < 40; i++) { s = await st(); if (s.running) break; await sleep(400); }
  check('自动机标已启动', s && s.running === true, 'gen=' + (s && s.gen));
  check('作业是后台补扫（foreground=false）',
        s && s.foreground === false, 'foreground=' + (s && s.foreground));

  // 记录播放头，让它自然播 6 秒，再看播放头有没有被拽到扫描进度
  const t0 = Number(await ev('Number(video.currentTime)'));
  await sleep(6000);
  const t1 = Number(await ev('Number(video.currentTime)'));
  const s2 = await st();
  const proc2 = Number(s2.processed) || 0;
  const moved = t1 - t0;
  console.log('  播放头 ' + t0.toFixed(2) + ' -> ' + t1.toFixed(2) +
              ' (走了 ' + moved.toFixed(2) + 's); 机标扫描到 ' + proc2.toFixed(2));
  // 关键判据：播放头绝不能被拽到机标的扫描位置上。
  // 机标解码比实时快，扫描位置会跑到播放头前面很远。
  const fcalls = Number(await ev('window.__followCalls')) || 0;
  await ev('window.__jp = ' + JSON.stringify(s2.job_path || ''));
  console.log('  探针: D.follow=' + await ev('String(D.follow)') +
              ' same=' + await ev('String(sameVideo(window.__jp))') +
              ' running=' + s2.running + ' paused=' + s2.paused +
              ' foreground=' + s2.foreground);
  check('播放头没被拽到机标扫描位置 (播放头 ' + t1.toFixed(2) +
        ' vs 扫描 ' + proc2.toFixed(2) + ')',
        Math.abs(t1 - proc2) > 1.0, '');
  check('播放头在正常前进', isFinite(moved) && moved > 0.3,
        '走了 ' + moved.toFixed(2) + 's');
  check('后台机标没有调用 followSeek（即使 D.follow=true 也不抢播放头）', fcalls === 0,
        'followSeek 被调 ' + fcalls + ' 次');

  console.log('\n[3] 点暂停 → 画面立刻交还用户');
  await ev('video.pause()');
  await sleep(400);
  check('D.follow = false', (await ev('D.follow')) === false);
  const p1 = Number(await ev('Number(video.currentTime)'));
  await sleep(2500);
  const p2 = Number(await ev('Number(video.currentTime)'));
  check('暂停后播放头不再被改动', isFinite(p2) && Math.abs(p2 - p1) < 0.05,
        p1.toFixed(3) + ' -> ' + p2.toFixed(3));
  const fcalls2 = Number(await ev('window.__followCalls')) || 0;
  check('暂停后仍然没有 followSeek 调用', fcalls2 === 0,
        '累计 ' + fcalls2 + ' 次');

  console.log('\n[4] 前台机标（用户主动点「机标」按钮）仍然要能带着画面走');
  await ev('D.follow = false');
  await ev("document.getElementById('detectBtn').click()");
  await sleep(3000);
  const s3 = await st();
  const fcalls3 = Number(await ev('window.__followCalls')) || 0;
  check('前台机标标记为 foreground=true', s3.foreground === true,
        'foreground=' + s3.foreground);
  check('前台机标会驱动画面（followSeek 被调用）', fcalls3 > 0,
        'followSeek 被调 ' + fcalls3 + ' 次');

  console.log('\n[5] 页面无 JS 异常');
  check('无异常', errs.length === 0, errs.slice(0, 2).join(' | '));

  console.log('\n通过 ' + ok + ' / 失败 ' + bad);
  try { chrome.kill(); } catch (e) {}
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error('测试崩了:', e.message); try { chrome.kill(); } catch (x) {} process.exit(2); });
