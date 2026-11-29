// 检测过程中截图：确认"比赛中"叠加与进度条
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const URL_ = 'http://127.0.0.1:8790/?t=' + Date.now();
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_app_test2';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9337', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--window-size=1680,1000', URL_], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async expr => { const r = await send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 400)); return r.result.value; };

(async () => {
  for (let i = 0; i < 60; i++) {
    try { const l = await (await fetch('http://127.0.0.1:9337/json/list')).json(); const p = l.find(t => t.type === 'page' && t.url.includes('8790')); if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; } } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(JSON.stringify(m.error))) : p.res(m.result); } };
  await send('Runtime.enable'); await send('Page.enable'); await sleep(1500);
  await ev(`(async()=>{const r=await fetch('/api/open',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})});applyOpen(await r.json());return 1})()`);
  await sleep(2000);
  await ev(`(async()=>{await fetch('/api/detect/clear',{method:'POST'});D.auto=[];D.detectedUntil=0;renderList();document.getElementById('detectBtn').click();return 1})()`);
  // 等到进入回合内再截图
  let shot = false;
  for (let i = 0; i < 40; i++) {
    await sleep(1000);
    const s = await ev(`({t: Math.round(document.getElementById('v').currentTime*10)/10, live: getComputedStyle(document.getElementById('live')).display, badge: document.getElementById('scanBadge').textContent, prog: document.getElementById('progText').textContent})`);
    if (s.live !== 'none' && s.t > 60) {
      console.log('截图时刻', JSON.stringify(s));
      const p = await send('Page.captureScreenshot', { format: 'png' });
      fs.writeFileSync('P:\\tracknet\\sig\\app_detecting.png', Buffer.from(p.data, 'base64'));
      shot = true; break;
    }
  }
  console.log('captured', shot);
  await ev(`fetch('/api/detect/stop',{method:'POST'})`);
  ws.close(); chrome.kill(); process.exit(0);
})().catch(e => { console.error('FAIL', e.message); try { chrome.kill(); } catch (_) {} process.exit(1); });
