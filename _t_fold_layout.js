/* 验收：展开「机标~频谱」「身份标注」后，画面区（#stage / video）必须当场跟着变；
   时间轴全展开时不许把画面区挤成 0（#tlbox 封顶 + 内部滚动）。
   只读页面。用法：node _t_fold_layout.js */
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_fold_layout';
const BASE = process.env.BASE || 'http://127.0.0.1:8766';
const CDP_PORT = '9398';
const sleep = ms => new Promise(r => setTimeout(r, ms));
let chrome = null, ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pend.set(i, {res, rej}); ws.send(JSON.stringify({id: i, method: m, params: p}));
});
const ev = async e => {
  const r = await send('Runtime.evaluate', {expression: e, returnByValue: true, awaitPromise: true});
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 800));
  return r.result.value;
};
const snap = `(()=>{
  const R = el => { const r = el.getBoundingClientRect();
    return Math.round(r.width) + '×' + Math.round(r.height) + ' @' + Math.round(r.y); };
  const st = document.getElementById('stage'), v = document.getElementById('v'),
        tb = document.getElementById('tlbox'), cv = document.getElementById('cv');
  return {stage: R(st), video: R(v), tlbox: R(tb),
          tlboxScroll: tb.scrollHeight + '/' + tb.clientHeight,
          cv: R(cv), auto: D.showAuto, idl: IDL.show, paused: v.paused};
})()`;
const frames = `new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(() => r(1), 80))))`;
const line = (tag, o) => console.log(tag.padEnd(26),
  'stage', o.stage.padEnd(16), 'video', o.video.padEnd(16),
  'tlbox', o.tlbox.padEnd(16), '滚', o.tlboxScroll.padEnd(10), 'auto/idl', o.auto + '/' + o.idl);

(async () => {
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--window-size=1680,1000', BASE + '/?t=' + Date.now()], {stdio: 'ignore'});
  for (let i = 0; i < 100; i++){
    try{
      const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('127.0.0.1:8766'));
      if (p){ ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    }catch(e){}
    await sleep(300);
  }
  if (!ws) throw new Error('连不上 Chrome 调试端口');
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  const errs = [];
  ws.onmessage = e => { const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)){ const p = pend.get(m.id); pend.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); return; }
    if (m.method === 'Runtime.exceptionThrown')
      errs.push((m.params.exceptionDetails.exception || {}).description || m.params.exceptionDetails.text); };
  await send('Runtime.enable');
  for (let i = 0; i < 90; i++){ if (await ev('!!(window.D && D.path && D.duration)').catch(() => false)) break; await sleep(400); }
  for (let i = 0; i < 60; i++){ if (await ev('document.getElementById("v").readyState >= 2 && document.getElementById("v").videoWidth > 0').catch(() => false)) break; await sleep(300); }
  await sleep(800);
  console.log('（全程暂停，不播放）');
  line('初始', await ev(snap));
  await ev(`document.getElementById('tlAutoBtn').click()`); await ev(frames);
  line('展开 机标~频谱', await ev(snap));
  await ev(`document.getElementById('idFold').click()`); await ev(frames);
  line('再展开 身份标注', await ev(snap));
  await ev(`document.getElementById('tlAutoBtn').click()`); await ev(frames);
  line('收起 机标~频谱', await ev(snap));
  await ev(`document.getElementById('idFold').click()`); await ev(frames);
  line('收起 身份标注', await ev(snap));
  /* 折叠整条时间轴 / 人标勾选框，也要让画面区当场变 */
  await ev(`document.getElementById('tlFold').click()`); await ev(frames);
  line('折叠整条时间轴', await ev(snap));
  await ev(`document.getElementById('tlFold').click()`); await ev(frames);
  line('展开整条时间轴', await ev(snap));
  await ev(`document.getElementById('manMode').click()`); await ev(frames);
  line('勾上 人标轨道', await ev(snap));
  await ev(`document.getElementById('manMode').click()`); await ev(frames);
  line('取消 人标轨道', await ev(snap));
  /* 窗口改大小（暂停中）也要跟着变 */
  await send('Emulation.setDeviceMetricsOverride', {width: 1180, height: 780, deviceScaleFactor: 1, mobile: false});
  await sleep(400); await ev(frames);
  line('窗口缩到 1180×780', await ev(snap));
  await send('Emulation.clearDeviceMetricsOverride');
  await sleep(400); await ev(frames);
  line('窗口还原', await ev(snap));
  if (errs.length) console.log('页面异常：', errs.slice(0, 5).map(s => String(s).split('\n')[0]));
  else console.log('页面异常：0 条');
  try{ chrome.kill(); }catch(e){}
  process.exit(0);
})().catch(e => { console.error('失败：', e.message); try{ chrome.kill(); }catch(_){} process.exit(2); });
