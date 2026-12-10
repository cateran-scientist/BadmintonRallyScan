// 隔离端口 8874 上验证两处修复（用户 2026-12-08 报）：
// ① 第一轨左栏的小喇叭点了要真的静音主视频
// ② 第一轨勾选框反选后主视频必须消失（不能从副轨缝隙里露出来）
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const BASE = 'http://127.0.0.1:8874';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_mute_chk';
const chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9379', '--user-data-dir=' + UD,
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
const click = async (x, y) => {
  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', clickCount: 1 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', clickCount: 1 });
};
const shot = async name => {
  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/' + name, Buffer.from(s.data, 'base64'));
  console.log('截图:', name);
};
let bad = 0;
const ck = (label, cond, extra) => {
  if (!cond) bad++;
  console.log((cond ? '✅' : '❌') + ' ' + label + (extra === undefined ? '' : ' → ' + JSON.stringify(extra)));
};

(async () => {
  for (let i = 0; i < 80; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9379/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8874'));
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
    if (await ev(`typeof D === 'object' && typeof applyLayout === 'function' && typeof toggleTrackMute === 'function'`).catch(() => false)) break;
    await sleep(300);
  }
  console.log('打开:', await ev(`(async()=>{const r=await fetch('/api/open',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({path:'P:/tracknet/annot.mp4'})});
    const j=await r.json(); applyOpen(j); return (j.name||'?')+' tracks='+(j.state.tracks||[]).length;})()`));
  for (let i = 0; i < 80; i++) {
    if (await ev(`video.readyState>=2 && video.videoWidth>0 && video.clientWidth>0`).catch(() => false)) break;
    await sleep(400);
  }
  for (let i = 0; i < 90; i++) {
    if (await ev(`(()=>{const h=$('mtracks');return h.children.length>=2 && [...h.children].every(e=>e.videoWidth>0 && e.readyState>=2);})()`).catch(() => false)) break;
    await sleep(400);
  }
  // 播放头钉到 60 s（phNow 在没跑时钟时读 D.ph；光 seek video 不会改它）
  await ev(`try{video.pause();}catch(e){}; video.currentTime=60; D.ph=60; D.playTo=null;
    D.tracks[2].offset=60;            // 第三轨原始偏移 2529.8 s，60 s 处根本不可见；临时拉回来凑「三条都在」的现场
    D.layoutLock=null; applyLayout(); fitCanvas(); draw(); 1`);
  await sleep(1500);
  for (let i = 0; i < 40; i++) {
    if (await ev(`(D.trackCell||[]).filter(Boolean).length>=3`).catch(() => false)) break;
    await sleep(300);
  }

  // ---- 现场：三条轨道都在 ----
  const info = await ev(`JSON.stringify({n:D.tracks.length,
    on:D.tracks.map(t=>t.on), muted:D.tracks.map(t=>!!t.muted),
    cells:(D.trackCell||[]).map(c=>c&&[c.box.x,c.box.y,c.box.w,c.box.h]),
    mainDisp:video.style.display||'(未设)', mainMuted:video.muted,
    subDisp:[...$('mtracks').children].map(e=>e.style.display||'(未设)')})`);
  console.log('初始:', info);
  const I = JSON.parse(info);
  ck('三条轨道都有格子', I.cells.filter(Boolean).length === 3, I.cells);
  ck('主视频初始可见', I.mainDisp !== 'none' && I.mainDisp === 'block', I.mainDisp);

  // ---- 取第一轨左栏两个按钮的屏幕坐标（绘制坐标 = CSS px，见 fitCanvas 的 setTransform(dpr)） ----
  const coords = await ev(`(()=>{
    const g=geom(), ln=(g.tracks||[]).find(t=>t.i===0);
    if(!ln) return null;
    const r=cv.getBoundingClientRect();
    const hit=(x,y)=>{const c=trackCtrlHit(x,y);return c?c.kind:null;};
    // 在命中区里扫一个确实能被识别成 chk / mute 的点
    const scan=(x0,x1)=>{for(let x=x0;x<=x1;x++){for(let y=Math.max(0,ln.y);y<=ln.y+ln.h;y++){if(hit(x,y)==='chk'||hit(x,y)==='mute') return x;}}return null;};
    let cx=null, mx=null;
    for(let x=TRKX-3;x<=TRKX+15;x++){for(let y=ln.y;y<=ln.y+ln.h;y++){if(hit(x,y)==='chk'){cx=x;break;}}if(cx!=null)break;}
    for(let x=TRKX+16;x<=TRKX+40;x++){for(let y=ln.y;y<=ln.y+ln.h;y++){if(hit(x,y)==='mute'){mx=x;break;}}if(mx!=null)break;}
    const cy=ln.y+ln.h/2;
    return {cx,mx,cy,rect:{l:r.left,t:r.top}, trkx:TRKX, ln:{y:ln.y,h:ln.h}};
  })()`);
  console.log('坐标:', JSON.stringify(coords));
  ck('找到第一轨 chk / mute 命中点', !!(coords && coords.cx != null && coords.mx != null), coords);
  const sx = coords.rect.l, sy = coords.rect.t;

  // ---- ① 反选第一轨：主视频要消失，两个副轨占满窗口 ----
  await click(sx + coords.cx, sy + coords.cy);
  await sleep(800);
  const A = JSON.parse(await ev(`JSON.stringify({on:D.tracks.map(t=>t.on),
    mainDisp:video.style.display||'(未设)', mainRectW:Math.round(video.getBoundingClientRect().width),
    mainMuted:video.muted, userMuted:!!D.userMuted,
    subDisp:[...$('mtracks').children].map(e=>e.style.display||'(未设)'),
    cells:(D.trackCell||[]).map((c,i)=>c?i:null).filter(v=>v!=null),
    cvCells:D.trackCell.length})`));
  console.log('反选后:', JSON.stringify(A));
  ck('第一轨已关', A.on[0] === false, A.on);
  ck('★ 主视频画面消失（display:none）', A.mainDisp === 'none', A.mainDisp);
  ck('★ 主视频不再占任何渲染面积', A.mainRectW === 0, A.mainRectW);
  ck('两个副轨都可见', A.subDisp.every(d => d === 'block'), A.subDisp);
  ck('排版里只剩副轨（主视频不是格子）', A.cells.join(',') === '1,2', A.cells);
  ck('主轨关掉后主视频静音（它不能 pause，是播放时钟）', A.mainMuted === true, A.mainMuted);
  await shot('sig/fix_track1_off.png');

  // ---- ② 勾回来：主视频要回到窗口 ----
  await click(sx + coords.cx, sy + coords.cy);
  await sleep(800);
  const B = JSON.parse(await ev(`JSON.stringify({on:D.tracks.map(t=>t.on),
    mainDisp:video.style.display||'(未设)', mainRectW:Math.round(video.getBoundingClientRect().width),
    mainMuted:video.muted, cells:(D.trackCell||[]).map(c=>c?1:0).join('')})`));
  console.log('勾回后:', JSON.stringify(B));
  ck('第一轨恢复', B.on[0] === true, B.on);
  ck('★ 主视频画面回来', B.mainDisp === 'block' && B.mainRectW > 100, [B.mainDisp, B.mainRectW]);
  ck('★ 主视频回到原始音量状态（不污染偏好）', B.mainMuted === false, B.mainMuted);
  ck('三个格子都在', B.cells === '111', B.cells);
  await shot('sig/fix_track1_on.png');

  // ---- ③ 第一轨小喇叭：点了要真的静音 ----
  await click(sx + coords.mx, sy + coords.cy);
  await sleep(600);
  const C = JSON.parse(await ev(`JSON.stringify({mainMuted:video.muted, userMuted:!!D.userMuted,
    trMuted:D.tracks.map(t=>!!t.muted), volIconDisp:$('muteIcon').style.display,
    volBtnTitle:$('muteBtn').title})`));
  console.log('点第一轨喇叭后:', JSON.stringify(C));
  ck('★ 主视频真的静音了', C.mainMuted === true, C.mainMuted);
  ck('静音状态记到用户偏好（D.userMuted）', C.userMuted === true, C.userMuted);
  ck('第一轨喇叭图标变成静音', C.trMuted[0] === true, C.trMuted);
  ck('播放条图标同步', C.volIconDisp === 'block', C.volIconDisp);

  // 再点一次：取消静音
  await click(sx + coords.mx, sy + coords.cy);
  await sleep(600);
  const Dd = JSON.parse(await ev(`JSON.stringify({mainMuted:video.muted, userMuted:!!D.userMuted,
    trMuted:D.tracks.map(t=>!!t.muted)})`));
  console.log('再点一次后:', JSON.stringify(Dd));
  ck('★ 再点能取消静音', Dd.mainMuted === false, Dd.mainMuted);

  // ---- ④ 副轨小喇叭仍在走自己的 tr.muted（回归） ----
  const sub = await ev(`(()=>{const g=geom(), ln=(g.tracks||[]).find(t=>t.i===1);
    if(!ln) return null; const r=cv.getBoundingClientRect();
    for(let x=TRKX+16;x<=TRKX+40;x++){for(let y=ln.y;y<=ln.y+ln.h;y++){
      const c=trackCtrlHit(x,y); if(c&&c.kind==='mute'&&c.i===1) return {x:r.left+x,y:r.top+ln.y+ln.h/2};}}
    return null;})()`);
  if (sub) {
    const before = await ev(`!!D.tracks[1].muted`);
    await click(sub.x, sub.y);
    await sleep(500);
    const after = JSON.parse(await ev(`JSON.stringify({tr:!!D.tracks[1].muted,
      el:$('mtracks').children[0].muted, main:video.muted})`));
    console.log('副轨喇叭:', JSON.stringify({before, ...after}));
    ck('副轨喇叭翻转自己的 tr.muted', after.tr === !before, [before, after.tr]);
    ck('副轨元素 muted 跟随', after.el === after.tr, [after.el, after.tr]);
    ck('副轨静音不影响主视频', after.main === false, after.main);
    await click(sub.x, sub.y);   // 还原
    await sleep(300);
  } else ck('找到副轨喇叭', false);

  // ---- ⑤ 全关：不该把第一轨硬拉回来 ----
  await ev(`D.tracks.forEach(t=>t.on=false); D.layoutLock=null; applyLayout(); draw(); 1`);
  await sleep(600);
  const E = JSON.parse(await ev(`JSON.stringify({mainDisp:video.style.display||'(未设)',
    sub:[...$('mtracks').children].map(e=>e.style.display||'(未设)'),
    cells:(D.trackCell||[]).length})`));
  console.log('全关后:', JSON.stringify(E));
  ck('★ 全关时画面全空（不硬拉回主视频）', E.mainDisp === 'none' && E.sub.every(d => d === 'none'), E);
  await ev(`D.tracks.forEach(t=>t.on=true); D.layoutLock=null; applyLayout(); draw(); 1`);
  await sleep(500);
  ck('恢复三条', await ev(`video.style.display==='block' && [...$('mtracks').children].every(e=>e.style.display==='block')`));

  console.log('\n结论：' + (bad ? ('❌ ' + bad + ' 项不通过') : '✅ 全部通过'));
  await shot('sig/fix_track1_final.png');
  chrome.kill(); process.exit(bad ? 2 : 0);
})().catch(e => { console.error('ERR', e.message); chrome.kill(); process.exit(1); });
