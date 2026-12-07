// 隔离端口 8852 上验证 debug「放大镜」：勾选 → 悬停出放大图、倍率可切、离开/靠近播放条时收起
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const BASE = 'http://127.0.0.1:8852';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mag';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9377', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--hide-scrollbars', '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600));
  return r.result.value;
};
const hover = (x, y) => send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', buttons: 0 });
const shot = async name => {
  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/' + name, Buffer.from(s.data, 'base64'));
  console.log('截图:', name);
};
// 只截放大镜那块（CSS 坐标），看得清内容
const shotClip = async (name) => {
  const b = await ev(`(()=>{const r=magCv.getBoundingClientRect();return {x:r.left,y:r.top,width:r.width,height:r.height};})()`);
  const s = await send('Page.captureScreenshot', { format: 'png', clip: { ...b, scale: 2 } });
  fs.writeFileSync('P:/tracknet/' + name, Buffer.from(s.data, 'base64'));
  console.log('截图:', name, JSON.stringify(b));
};

(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9377/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8852'));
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
  for (let i = 0; i < 50; i++) {
    if (await ev(`typeof D === 'object' && !!$('magChk')`).catch(() => false)) break;
    await sleep(300);
  }
  // 打开视频（隔离服务，路径直传）
  console.log('打开:', await ev(`(async()=>{const r=await fetch('/api/open',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({path:'P:/tracknet/annot.mp4'})});
    const j=await r.json(); applyOpen(j); return j.name||JSON.stringify(j).slice(0,120);})()`));
  for (let i = 0; i < 60; i++) {
    if (await ev(`video.readyState>=2 && video.videoWidth>0 && video.clientWidth>0`).catch(() => false)) break;
    await sleep(400);
  }
  await ev(`video.pause(); video.currentTime=30; 1`);
  await sleep(900);
  const rect = await ev(`(()=>{const r=video.getBoundingClientRect();return {l:r.left,t:r.top,w:r.width,h:r.height};})()`);
  console.log('画面矩形:', JSON.stringify(rect));

  // 未勾选时悬停：不应出现
  await hover(rect.l + rect.w * 0.5, rect.t + rect.h * 0.55); await sleep(300);
  console.log('未勾选 →', await ev(`[magCv.style.display || '(空)', MAG.on]`));

  // 勾选放大镜（localStorage 里可能留着上次的倍率与勾选，先归零再勾）
  await ev(`MAG.on=false; $('magChk').checked=false; $('magChk').click(); 1`);
  await sleep(120);
  // 悬停在球员脚下（有细节），并从 UI 切到 2×
  await ev(`$('magSel').value='2'; $('magSel').dispatchEvent(new Event('change')); 1`);
  await hover(rect.l + rect.w * 0.41, rect.t + rect.h * 0.72); await sleep(400);
  console.log('2× →', JSON.stringify(await ev(`[MAG.zoom, magCv.style.display]`)));
  await shotClip('sig/mag_2x_clip.png');
  // 位置规则：默认光标左上角；超出画面区就贴边；贴边仍压到指针才翻右下
  const probe = async (label, cx, cy) => {
    await hover(cx, cy); await sleep(350);
    const p = await ev(`(()=>{const s=$('stage').getBoundingClientRect(), r=magCv.getBoundingClientRect();
      const S=240, mx=MAG.pt[0]-s.left, my=MAG.pt[1]-s.top;
      const lx=r.left-s.left, ly=r.top-s.top;
      const overlap = mx>lx-2 && mx<lx+S+2 && my>ly-2 && my<ly+S+2;
      const atEdge = lx<=0.5 || ly<=0.5 || lx+S>=s.width-0.5 || ly+S>=s.height-0.5 ||
                     Math.abs(lx-(mx-S-18))<1.5 || Math.abs(ly-(my-S-18))<1.5;
      return {mx:+mx.toFixed(1), my:+my.toFixed(1), lx:+lx.toFixed(1), ly:+ly.toFixed(1),
              sw:+s.width.toFixed(0), sh:+s.height.toFixed(0), overlap, atEdge,
              exactUL: Math.abs(lx-(mx-S-18))<1.5 && Math.abs(ly-(my-S-18))<1.5,
              exactBR: Math.abs(lx-(mx+18))<1.5 && Math.abs(ly-(my+18))<1.5};})()`);
    console.log(label, JSON.stringify(p), p.overlap ? '❌压到指针' : '✅不压指针');
    return p;
  };
  await probe('画面中部 →', rect.l + rect.w * 0.41, rect.t + rect.h * 0.72);   // 期望：左上角
  await probe('贴左边缘(纵向够高) →', rect.l + 12, rect.t + rect.h * 0.9);      // 期望：lx=0 贴边、不翻
  await probe('贴左边缘(纵向居中) →', rect.l + 12, rect.t + rect.h * 0.35);    // 贴边会压到指针 → 翻右下
  await probe('贴上边缘 →', rect.l + rect.w * 0.5, rect.t + 8);                 // 贴边会压到指针 → 翻右下
  await shot('sig/mag_edge.png');

  // 球场标定的放大镜也要在左上角
  await ev(`$('roiChk').checked=true; const c=$('courtShowChk'); if(c) c.checked=true; roiLayout();
           $('courtEditBtn').click(); 1`);
  await sleep(400);
  await hover(rect.l + rect.w * 0.5, rect.t + rect.h * 0.5); await sleep(500);
  const pos3 = await ev(`(()=>{const s=$('stage').getBoundingClientRect(), r=loupeCv.getBoundingClientRect();
    return {show:loupeCv.style.display, mx:+(${rect.l + rect.w * 0.5}-s.left).toFixed(1),
            my:+(${rect.t + rect.h * 0.5}-s.top).toFixed(1),
            lx:+(r.left-s.left).toFixed(1), ly:+(r.top-s.top).toFixed(1), w:loupeCv.clientWidth};})()`);
  console.log('球场放大镜 →', JSON.stringify(pos3),
    '左上角?', Math.abs(pos3.lx - (pos3.mx - (pos3.w || 190) - 18)) < 1.5 &&
              Math.abs(pos3.ly - (pos3.my - (pos3.w || 190) - 18)) < 1.5);
  await shot('sig/court_loupe_pos.png');
  await ev(`$('courtEditBtn').click(); 1`); await sleep(200);

  // 在 debug 叠加层上画一个黄色方块，验证「放大镜会把叠加层一起放大」
  await ev(`(()=>{const r=video.getBoundingClientRect(), s=$('stage').getBoundingClientRect(), dpr=devicePixelRatio||1;
    dbgCv.style.display='block'; dbgCv.style.left=(r.left-s.left)+'px'; dbgCv.style.top=(r.top-s.top)+'px';
    dbgCv.style.width=r.width+'px'; dbgCv.style.height=r.height+'px';
    dbgCv.width=Math.round(r.width*dpr); dbgCv.height=Math.round(r.height*dpr);
    dbgCtx.setTransform(dpr,0,0,dpr,0,0); dbgCtx.clearRect(0,0,r.width,r.height);
    dbgCtx.fillStyle='#ffe14d'; dbgCtx.fillRect(r.width*0.41-25, r.height*0.72-25, 50, 50); return 1;})()`);
  await hover(rect.l + rect.w * 0.41, rect.t + rect.h * 0.72); await sleep(400);
  await shotClip('sig/mag_overlay_clip.png');
  await ev(`dbgCtx.clearRect(0,0,dbgCv.width,dbgCv.height); dbgCv.style.display='none'; 1`);
  await shot('sig/mag_full.png');

  // 切到 16×
  await ev(`$('magSel').value='16'; $('magSel').dispatchEvent(new Event('change')); 1`);
  await sleep(200);
  await hover(rect.l + rect.w * 0.41 + 4, rect.t + rect.h * 0.72 - 3); await sleep(400);
  console.log('16× →', JSON.stringify(await ev(`[MAG.zoom, magCv.style.display, localStorage.getItem('tl.mag')]`)));
  await shotClip('sig/mag_16x_clip.png');

  // 悬停到播放条上：应收起
  const vb = await ev(`(()=>{const r=$('videobar').getBoundingClientRect();return [r.left+r.width*0.5, r.top+r.height*0.5];})()`);
  await hover(vb[0], vb[1]); await sleep(300);
  console.log('移到播放条 →', JSON.stringify(await ev(`[magCv.style.display, MAG.pt]`)));

  // 移出画面（右侧面板）→ 收起
  await hover(rect.l + rect.w * 0.5, rect.t + rect.h * 0.55); await sleep(250);
  await hover(1650, 400); await sleep(300);
  console.log('移出画面 →', JSON.stringify(await ev(`[magCv.style.display, MAG.pt]`)));

  // 取消勾选后再悬停：不出
  await ev(`$('magChk').click(); 1`); await sleep(120);
  await hover(rect.l + rect.w * 0.45, rect.t + rect.h * 0.5); await sleep(300);
  console.log('取消勾选 →', JSON.stringify(await ev(`[MAG.on, magCv.style.display]`)));

  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
