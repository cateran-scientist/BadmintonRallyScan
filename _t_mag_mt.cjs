// 隔离端口 8872 上验证 debug「放大镜」在多机位排版下的行为：
// 每个画面格子 hover 都要出放大镜，且取样来自「指针所在那条轨道」的 video（不是主视频）
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const BASE = 'http://127.0.0.1:8872';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mag_mt';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9378', '--user-data-dir=' + UD,
  '--no-first-run', '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--mute-audio', '--hide-scrollbars', '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pending = new Map();
const send = (m, p = {}) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p }));
});
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 800));
  return r.result.value;
};
const hover = (x, y) => send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', buttons: 0 });
const shot = async name => {
  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/' + name, Buffer.from(s.data, 'base64'));
  console.log('截图:', name);
};
const shotClip = async (name) => {
  const b = await ev(`(()=>{const r=magCv.getBoundingClientRect();return {x:r.left,y:r.top,width:r.width,height:r.height};})()`);
  const s = await send('Page.captureScreenshot', { format: 'png', clip: { ...b, scale: 2 } });
  fs.writeFileSync('P:/tracknet/' + name, Buffer.from(s.data, 'base64'));
  console.log('截图:', name, JSON.stringify(b));
};

(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9378/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8872'));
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
  console.log('打开:', await ev(`(async()=>{const r=await fetch('/api/open',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({path:'P:/tracknet/annot.mp4'})});
    const j=await r.json(); applyOpen(j); return (j.name||'?')+' tracks='+(j.state.tracks||[]).length;})()`));
  for (let i = 0; i < 60; i++) {
    if (await ev(`video.readyState>=2 && video.videoWidth>0 && video.clientWidth>0`).catch(() => false)) break;
    await sleep(400);
  }
  // 等第二轨（竖拍手机片）也解码出画面
  for (let i = 0; i < 80; i++) {
    if (await ev(`(()=>{const h=$('mtracks');return h.children.length>0 && h.children[0].videoWidth>0 && h.children[0].readyState>=2;})()`).catch(() => false)) break;
    await sleep(400);
  }
  await ev(`video.pause(); video.currentTime=30; 1`);
  await sleep(1500);
  // 排版格子要两条都在
  for (let i = 0; i < 30; i++) {
    if (await ev(`(D.trackCell||[]).filter(Boolean).length>=2`).catch(() => false)) break;
    await sleep(300);
  }
  console.log('轨道数:', await ev(`D.tracks.length`),
    ' 格子:', await ev(`JSON.stringify((D.trackCell||[]).map(c=>c&&c.box&&[c.box.x,c.box.y,c.box.w,c.box.h]))`));
  console.log('画面矩形:', await ev(`JSON.stringify((D.trackCell||[]).map(c=>c&&(()=>{const r=c.el.getBoundingClientRect();return {l:Math.round(r.left),t:Math.round(r.top),w:Math.round(r.width),h:Math.round(r.height)};})()))`));

  // 记录每次 drawImage 的视频源（0=主视频, 1..=副轨序号）
  await ev(`(()=>{window._magSrc=[]; if(!magCtx.__orig){magCtx.__orig=magCtx.drawImage.bind(magCtx);
    magCtx.drawImage=function(s,...a){ if(s&&s.tagName==='VIDEO'){ window._magSrc.push(s===video?0:(Array.prototype.indexOf.call($('mtracks').children,s)+1)); }
      else window._magSrc.push('cv'); return magCtx.__orig(s,...a); };} return 1;})()`);

  // 勾选放大镜 + 16×
  await ev(`MAG.on=false; $('magChk').checked=false; $('magChk').click(); 1`);
  await sleep(120);
  await ev(`$('magSel').value='16'; $('magSel').dispatchEvent(new Event('change')); 1`);
  await sleep(150);

  // 取样核对：放大镜画布上 (160,120) 那点应当等于「光标右移 40 画布 px」对应的源像素
  const probe = async (label, cx, cy) => {
    await hover(cx, cy); await sleep(400);
    const r = await ev(`(()=>{
      const cell=trackCellAt(${cx},${cy});
      const out={disp:magCv.style.display||'(空)', src:(window._magSrc||[]).slice(-6)};
      if(!cell) return out;
      const el=cell.el, i=el===video?0:(Array.prototype.indexOf.call($('mtracks').children,el)+1);
      out.cell=i;
      const mr=mediaRect(el), vis=magVisibleRect(cell,mr);
      const vw=el.videoWidth, vh=el.videoHeight, k=vw/mr.width;
      const size=240, zoom=Math.max(1,MAG.zoom||4), spanS=size/zoom;
      const vx0=Math.max(0,(vis.left-mr.left)*k), vy0=Math.max(0,(vis.top-mr.top)*k);
      const vx1=Math.min(vw,(vis.left+vis.width-mr.left)*k), vy1=Math.min(vh,(vis.top+vis.height-mr.top)*k);
      const sw=Math.min(spanS*k,vx1-vx0,vy1-vy0);
      const x=${cx}-mr.left, y=${cy}-mr.top;
      const sx=Math.max(vx0,Math.min(vx1-sw,(x-spanS/2)*k)), sy=Math.max(vy0,Math.min(vy1-sw,(y-spanS/2)*k));
      const sc=size/sw;
      // 画布 CSS (160,120) → 源像素
      const pxs=Math.floor(sx+160/sc), pys=Math.floor(sy+120/sc);
      const c=document.createElement('canvas'); c.width=c.height=1;
      const g=c.getContext('2d'); g.imageSmoothingEnabled=false;
      g.drawImage(el,pxs,pys,1,1,0,0,1,1);
      const ref=Array.from(g.getImageData(0,0,1,1).data).slice(0,3);
      const dpr=devicePixelRatio||1;
      const got=Array.from(magCtx.getImageData(Math.round(160*dpr),Math.round(120*dpr),1,1).data).slice(0,3);
      out.d=Math.abs(ref[0]-got[0])+Math.abs(ref[1]-got[1])+Math.abs(ref[2]-got[2]);
      out.ref=ref; out.got=got; out.sw=+sw.toFixed(2); out.sc=+sc.toFixed(2);
      // 另一条轨道同一点的颜色（证明两条画面确实不同）
      const others=(D.trackCell||[]).filter((c2,j)=>c2&&j!==i&&c2.el.videoWidth>0);
      if(others.length){ const o=others[0], om=mediaRect(o.el), ok=o.el.videoWidth/om.width;
        const oc=document.createElement('canvas'); oc.width=oc.height=1; const og=oc.getContext('2d');
        og.imageSmoothingEnabled=false;
        og.drawImage(o.el, Math.round((${cx}-om.left)*ok), Math.round((${cy}-om.top)*ok),1,1,0,0,1,1);
        out.other=Array.from(og.getImageData(0,0,1,1).data).slice(0,3);
      }
      return out;})()`);
    console.log(label, JSON.stringify(r));
    return r;
  };

  const cells = await ev(`JSON.stringify((D.trackCell||[]).map(c=>c&&c.box))`);
  const box = JSON.parse(cells);
  const st = await ev(`(()=>{const r=$('stage').getBoundingClientRect();return {l:r.left,t:r.top};})()`);
  const at = (b, fx, fy) => [st.l + b.x + b.w * fx, st.t + b.y + b.h * fy];

  console.log('--- 逐格悬停 ---');
  const r1 = await probe('格子1(主视频) →', ...at(box[0], 0.45, 0.6));
  await shotClip('sig/mag_mt_cell1.png');
  const r2 = await probe('格子2(竖拍副轨) →', ...at(box[1], 0.5, 0.45));
  await shotClip('sig/mag_mt_cell2.png');
  await shot('sig/mag_mt_full.png');

  // 格子之间的空隙：不该出放大镜
  const gapX = st.l + box[0].x + box[0].w + 3, gapY = st.t + box[0].y + box[0].h * 0.5;
  await hover(gapX, gapY); await sleep(300);
  console.log('格子间空隙 →', JSON.stringify(await ev(`[magCv.style.display||'(空)', MAG.pt]`)));

  // 副轨贴边（裁剪/边界钳住时仍要出，且取样不越出可见区）
  // ★ 画面格子最下面一截被播放条盖着（hover 播放条本来就该收起放大镜），所以贴下边取「播放条上沿再往上 10 px」
  const vb = await ev(`(()=>{const r=$('videobar').getBoundingClientRect();return {t:r.top};})()`);
  const r3 = await probe('副轨贴右边 →', st.l + box[1].x + box[1].w - 6, st.t + box[1].y + box[1].h * 0.5);
  const r4 = await probe('副轨贴下边(播放条上方) →',
    st.l + box[1].x + box[1].w * 0.5, Math.min(st.t + box[1].y + box[1].h - 6, vb.t - 10));

  // 回主视频，切 2× 看平滑（2× 是平滑重采样，像素逐点对比不适用，只核对显示与取样源）
  await ev(`$('magSel').value='2'; $('magSel').dispatchEvent(new Event('change')); 1`);
  await sleep(150);
  const r5 = await probe('主视频 2× →', ...at(box[0], 0.41, 0.72));

  // ---- 单画面回归：把副轨关掉，回到「只有一个画面」的老场景，放大镜行为不能变 ----
  await ev(`$('magSel').value='16'; $('magSel').dispatchEvent(new Event('change')); 1`);
  await ev(`D.tracks[1].on=false; D.tracks[2].on=false; applyLayout(); draw(); 1`);
  await sleep(600);
  const cells1 = JSON.parse(await ev(`JSON.stringify((D.trackCell||[]).filter(Boolean).map(c=>c.box))`));
  const st1 = await ev(`(()=>{const r=$('stage').getBoundingClientRect();return {l:r.left,t:r.top};})()`);
  const r6 = await probe('单画面 →', st1.l + cells1[0].x + cells1[0].w * 0.45, st1.t + cells1[0].y + cells1[0].h * 0.6);
  await ev(`D.tracks[1].on=true; D.tracks[2].on=true; applyLayout(); draw(); 1`);

  // 汇总判定（像素对比只在 16× 硬像素档有效）
  const hard = [r1, r2, r3, r4, r6];
  const okDisp = hard.concat([r5]).every(r => r.disp === 'block');
  const okSrc = hard.concat([r5]).every(r => r.cell !== undefined &&
    r.src.slice().reverse().find(v => typeof v === 'number') === r.cell);
  const okPix = hard.every(r => r.d === undefined || r.d <= 24);
  const diff = r2 && r2.other ? Math.abs(r2.got[0] - r2.other[0]) + Math.abs(r2.got[1] - r2.other[1]) + Math.abs(r2.got[2] - r2.other[2]) : -1;
  console.log('\n判定：每格都出放大镜', okDisp ? '✅' : '❌',
    '| 取样源=指针所在轨道', okSrc ? '✅' : '❌',
    '| 取样像素对得上', okPix ? '✅' : '❌',
    '| 副轨与主视频同点色差', diff);

  chrome.kill(); process.exit(0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
