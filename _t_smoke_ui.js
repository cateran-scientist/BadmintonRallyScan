/* 页面冒烟测试（只读）：用无头 Chrome 打开 8766，确认新 trackRows 在真实页面里
   能算出 30 个号、44 个去重框，且自动落盘被「内容等价」守卫拦住（不把缩略图索引顶成旧版）。
   用法：node _t_smoke_ui.js
*/
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_smoke_track';
const BASE = process.env.BASE || 'http://127.0.0.1:8766';
const CDP_PORT = '9397';
const sleep = ms => new Promise(r => setTimeout(r, ms));
let chrome = null, ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pend.set(i, {res, rej}); ws.send(JSON.stringify({id: i, method: m, params: p}));
});
const ev = async e => {
  const r = await send('Runtime.evaluate', {expression: e, returnByValue: true, awaitPromise: true});
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
};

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
  const errs = [], logs = [];
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)){ const p = pend.get(m.id); pend.delete(m.id);
      m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); return; }
    if (m.method === 'Runtime.exceptionThrown')
      errs.push((m.params.exceptionDetails.exception || {}).description ||
                m.params.exceptionDetails.text);
    if (m.method === 'Runtime.consoleAPICalled'){
      const t = (m.params.args || []).map(a => a.value === undefined ? a.description : a.value).join(' ');
      if (/轨迹落盘|Uncaught|TypeError|ReferenceError/.test(t)) logs.push(t);
    }
  };
  await send('Runtime.enable'); await send('Page.enable');
  for (let i = 0; i < 90; i++){ if (await ev('!!(D.path && D.duration)').catch(() => false)) break; await sleep(400); }
  for (let i = 0; i < 60; i++){ if (await ev('!!(D.pexp && D.pexp.people)').catch(() => false)) break; await sleep(500); }
  await sleep(800);
  console.log('页面：', await ev('D.name'), '时长', await ev('(D.duration||0).toFixed(1)'));

  const r = await ev(`(()=>{
    const t = (D.vtracks && D.vtracks['ylp640_256']) || ensureVariantTracks('ylp640_256');
    if (!t) return {err: 'ensureVariantTracks 返回 null（场地标定没加载？）'};
    const rows = D.pexp.people.ylp640_256;
    let drop = 0, tot = 0;
    for (const [tt, ds] of rows) for (const p of ds){ tot++; if (p.__drop) drop++; }
    return {nIds: t.nIds, nDedup: t.nDedup, nNoTorso: t.nNoTorso,
            nBirthBlocked: t.nBirthBlocked, nRelink: t.nRelink,
            frames: t.tracks.length, dets: t.tracks.reduce((s, x) => s + x[1].length, 0),
            drop, tot,
            sample: t.tracks[100] ? t.tracks[100][1].map(e => [e[0], +e[1].toFixed(3), +e[2].toFixed(3)]) : []};
  })()`);
  console.log('追踪：', JSON.stringify(r));
  await sleep(3500);                      /* 等 dumpPoseTracks 走完 */
  console.log('控制台（轨迹落盘相关）：');
  for (const l of logs) console.log('   ', l);
  if (errs.length){
    console.log('!! 页面异常', errs.length, '条：');
    for (const e of errs.slice(0, 6)) console.log('   ', String(e).split('\n')[0]);
  } else console.log('页面异常：0 条');
  try{ chrome.kill(); }catch(e){}
  process.exit(errs.length ? 1 : 0);
})().catch(e => { console.error('失败：', e.message); try{ chrome.kill(); }catch(_){} process.exit(2); });
