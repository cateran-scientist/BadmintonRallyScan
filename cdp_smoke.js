// 最终冒烟：新页面加载 → 列表 36 → 点击播放 → 无异常
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8766/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_app_smoke';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9338', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map(); const errs = [];
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async expr => { const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 400)); return r.result.value; };

(async () => {
  for (let i = 0; i < 60; i++) {
    try { const l = await (await fetch('http://127.0.0.1:9338/json/list')).json(); const p = l.find(t => t.type === 'page' && t.url.includes('8766')); if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; } } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); } else if (m.method === 'Runtime.exceptionThrown') errs.push(m.params.exceptionDetails.text); };
  await send('Runtime.enable'); await send('Page.enable'); await sleep(3500);
  const st = await ev(`({auto: D.auto.length, manual: D.manual.length, until: D.detectedUntil,
      items: document.querySelectorAll('.item').length, memo: document.getElementById('detMemo').textContent,
      live: getComputedStyle(document.getElementById('live')).display})`);
  console.log('1) 加载状态', JSON.stringify(st));
  // 点第二行播放
  const play = await ev(`(async () => {
    const el = document.querySelectorAll('.item')[1];
    el.click();
    await new Promise(r => setTimeout(r, 1500));
    return {t: document.getElementById('v').currentTime, paused: document.getElementById('v').paused,
            playing: el.className, playTo: D.playTo};
  })()`);
  console.log('2) 点击第 2 行', JSON.stringify(play));
  await sleep(16000);
  const after = await ev(`({t: document.getElementById('v').currentTime, paused: document.getElementById('v').paused, live: getComputedStyle(document.getElementById('live')).display})`);
  console.log('3) 播放结束', JSON.stringify(after));
  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:\\tracknet\\sig\\app_final.png', Buffer.from(s.data, 'base64'));
  console.log('4) 异常', JSON.stringify(errs));
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
