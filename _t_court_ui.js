// 球场标定 UI 验收（隔离服务 8866 + 状态副本，测完不碰真实 8766）
const { spawn } = require('child_process');
const fs = require('fs');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_court_ui2';
const BASE = process.env.BASE || 'http://127.0.0.1:8866';
const CDP_PORT = "9398";
let chrome = null;
const sleep = ms => new Promise(r => setTimeout(r, ms));
let ws, id = 0; const pend = new Map();
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => {
  const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error((e + '\n' + JSON.stringify(r.exceptionDetails)).slice(0, 900));
  return r.result.value;
};
let ok = 0, bad = 0;
const check = (name, cond, extra) => {
  if (cond) { ok++; console.log('  [PASS] ' + name + (extra ? '  ' + extra : '')); }
  else { bad++; console.log('  [FAIL] ' + name + (extra ? '  ' + extra : '')); }
};
async function shot(name) {
  const s = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync('P:/tracknet/.screenshots/' + name, Buffer.from(s.data, 'base64'));
}
async function connect() {
  const l = await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json();
  const p = l.find(t => t.type === 'page' && t.url.includes('127.0.0.1:' + BASE.split(':')[2]));
  if (!p) throw new Error('找不到页面');
  ws = new WebSocket(p.webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)) { const q = pend.get(m.id); pend.delete(m.id); m.error ? q.rej(new Error(JSON.stringify(m.error))) : q.res(m.result); }
  };
  await send('Runtime.enable'); await send('Page.enable');
}
async function waitVideo() {
  for (let i = 0; i < 120; i++) { if (await ev('!!(D.path && D.duration)').catch(() => false)) return true; await sleep(300); }
  return false;
}
async function clickAt(x, y) {
  await ev(`(()=>{const r=roiCv.getBoundingClientRect();
    const o={clientX:${x},clientY:${y},bubbles:true,cancelable:true,button:0,pointerId:1,pointerType:'mouse',isPrimary:true};
    roiCv.dispatchEvent(new PointerEvent('pointerdown',o));
    roiCv.dispatchEvent(new PointerEvent('pointerup',o));})()`);
  await sleep(80);
}
async function rightClickAt(x, y) {
  await ev(`(()=>{const o={clientX:${x},clientY:${y},bubbles:true,cancelable:true,button:2,pointerId:1,pointerType:'mouse'};
    roiCv.dispatchEvent(new PointerEvent('pointerdown',o));
    roiCv.dispatchEvent(new MouseEvent('contextmenu',o));
    roiCv.dispatchEvent(new PointerEvent('pointerup',o));})()`);
  await sleep(60);
}
const menuClick = t => ev(`(()=>{const m=$('menu');const d=[...m.children].find(x=>x.textContent.indexOf(${JSON.stringify(t)})===0);
  if(!d) return false; d.click(); return true;})()`);
const menuText = () => ev(`$('menu').innerText.replace(/\\n/g,' | ')`);

(async () => {
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=' + CDP_PORT,
    '--user-data-dir=' + UD, '--no-first-run', '--no-default-browser-check', '--mute-audio',
    '--hide-scrollbars', '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  for (let i = 0; i < 100; i++) {
    try { await (await fetch('http://127.0.0.1:' + CDP_PORT + '/json/list')).json(); if (await connect().then(() => true).catch(() => false)) break; } catch (e) {}
    await sleep(300);
  }
  if (!ws) throw new Error('连不上调试端口');
  if (!await waitVideo()) throw new Error('视频没加载');
  await sleep(1500);
  console.log('视频:', await ev('D.name'), '轨道:', await ev('D.tracks.length'));

  // 清掉上一次测试可能留下的 localStorage（显示球场勾选 / 满窗）
  // 跳到「多机位同时可见」的时刻，并把轨道都打开（用户状态里主轨可能被关掉，那是他自己的选择）
  await ev(`(()=>{D.tracks.forEach(t=>{t.on=true}); seekProject(20); D.layoutLock=null; applyLayout(); draw();})()`);
  await sleep(1500);
  await ev('if($("courtShowChk"))$("courtShowChk").checked=true; roiLayout();');
  await sleep(600);

  console.log('\n== A 多机位：每个画面都画自己的标线 ==');
  check('三个画面都参与排版', await ev('(D.trackCell||[]).filter(c=>c&&c.el&&c.el.style.display!=="none").length') >= 2,
        'panes=' + await ev('(D.trackCell||[]).filter(c=>c&&c.el&&c.el.style.display!=="none").length'));
  check('标定层铺满整个 stage', await ev('roiCv.clientWidth === $("stage").clientWidth && roiCv.clientHeight === $("stage").clientHeight'),
        await ev('roiCv.clientWidth + "x" + roiCv.clientHeight + " vs " + $("stage").clientWidth + "x" + $("stage").clientHeight'));
  check('courtPanes 覆盖所有可见轨道', await ev('courtPanes().length') >= 2, 'n=' + await ev('courtPanes().length'));
  await shot('court_after_multi.png');

  console.log('\n== B 满窗标定 ==');
  await ev('beginCourtEdit(0,0,0,false)');
  await sleep(1200);
  check('进了标定模式', await ev('courtEdit && courtMax'));
  const nLines = await ev('courtData.lines.length');
  await shot('court_after_edit.png');

  // B2 点在「画出来的线段」上、但离两个标定点都很远的位置 → 以前点不中
  const probe = JSON.parse(await ev(`(()=>{
    const z = courtZones(), np = netPlaneCorners();
    const r = courtPaneRect();
    const K = Math.min(r.width, r.height);
    const dDotMin = 45, dSegMin = 45;      // 旧代码：线 18px / 端点 26px —— 45px 外必然点不中
    let best=null;
    courtData.lines.forEach((l,i)=>{
      const [a,b] = courtDrawSeg(l, z, np);
      for (let t=0.04;t<=0.96;t+=0.02){
        const x=a[0]+(b[0]-a[0])*t, y=a[1]+(b[1]-a[1])*t;
        const dDot = Math.min(Math.hypot((x-l.p1[0])*r.width,(y-l.p1[1])*r.height),
                              Math.hypot((x-l.p2[0])*r.width,(y-l.p2[1])*r.height));
        const dSeg = distToSegPt(x*r.width, y*r.height, l.p1, l.p2, r.width, r.height);
        const cx = r.left + x*r.width, cy = r.top + y*r.height;
        if (dDot<dDotMin || dSeg<dSegMin) continue;
        if (cx<6 || cy<6 || cx>r.left+r.width-6 || cy>r.top+r.height-6) continue;
        const score = dSeg + dDot;
        if (!best || score>best.score) best={i,t,dDot,dSeg,cx,cy,score:score};
      }
    });
    return JSON.stringify(best);
  })()`));
  console.log('  探测点:', JSON.stringify(probe));
  if (probe && probe.cx) {
    await ev('courtSel=-1; courtSelEnd=null; courtInfoText(); roiDraw();');
    await clickAt(probe.cx, probe.cy);
    const sel = await ev('courtSel');
    check('点线上远离标定点的位置也能选中', sel === probe.i, 'courtSel=' + sel + ' 期望=' + probe.i +
          `（离标定点 ${Math.round(probe.dDot)}px、离标定段 ${Math.round(probe.dSeg)}px）`);
  } else {
    check('找到可验证的探测点', false);
  }

  // B3 点空白 → 取消选中
  await ev('courtSel=-1; roiDraw();');
  const blank = JSON.parse(await ev(`(()=>{const r=courtPaneRect();
     for(const p of [[0.02,0.06],[0.98,0.06],[0.5,0.04],[0.02,0.95]]){
       const cx=r.left+p[0]*r.width, cy=r.top+p[1]*r.height;
       if(nearestLine(p[0]*r.width,p[1]*r.height,r)==null) return JSON.stringify({cx,cy});}
     return 'null';})()`));
  if (blank) {
    await clickAt(blank.cx, blank.cy);
    check('点空白处取消选中', (await ev('courtSel')) === -1);
  }

  // B4 空白处右键 → 增加标线
  await ev('courtSel=-1; courtSelEnd=null; roiDraw();');
  const emptyPt = JSON.parse(await ev(`(()=>{const r=courtPaneRect();
     for(const p of [[0.5,0.30],[0.5,0.45],[0.3,0.25],[0.7,0.28]]){
       const cx=r.left+p[0]*r.width, cy=r.top+p[1]*r.height;
       if(nearestLine(p[0]*r.width,p[1]*r.height,r)==null) return JSON.stringify({cx,cy});}
     return 'null';})()`));
  await rightClickAt(emptyPt.cx, emptyPt.cy);
  const mt = await menuText();
  console.log('  空白右键菜单:', mt);
  check('空白右键有「增加标线」', /增加标线/.test(mt));
  check('菜单里没有类别命令（左边线…）', !/右边线|近端底线|球门/.test(mt));
  check('点「增加标线」', await menuClick('增加标线'));
  await sleep(250);
  check('加线后弹出改名框', await ev('$("courtNameBox").style.display === "block"'));
  check('线数 +1', (await ev('courtData.lines.length')) === nLines + 1, 'now=' + await ev('courtData.lines.length'));
  check('新线是参考线类型', (await ev('courtData.lines[courtData.lines.length-1].type')) === 'extra');

  // B5 重名拦截
  await ev('$("courtNameIn").value="左边线"; $("courtNameOk").click();');
  await sleep(120);
  const err1 = await ev('$("courtNameErr").textContent');
  check('撞内建名被拦下', /内建标线/.test(err1), err1);
  await ev('$("courtNameIn").value="右边界"; $("courtNameOk").click();');
  await sleep(120);
  check('正常名字能收下', (await ev('courtData.lines[courtData.lines.length-1].name')) === '右边界');
  check('改名框已关', await ev('$("courtNameBox").style.display === "none"'));

  // 改名框里的键盘不能穿透到播放器（空格 = 播放/暂停，Esc = 取消整个标定）
  await ev('openCourtRename(courtData.lines.length-1)');
  await sleep(150);
  const paused0 = await ev('video.paused');
  await ev(`$('courtNameIn').dispatchEvent(new KeyboardEvent('keydown',{key:' ',code:'Space',bubbles:true,cancelable:true}))`);
  await sleep(120);
  check('改名框里按空格不会播放/暂停', (await ev('video.paused')) === paused0);
  await ev(`$('courtNameIn').dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',code:'Escape',bubbles:true,cancelable:true}))`);
  await sleep(120);
  check('Esc 只关改名框、不退出标定', (await ev('$("courtNameBox").style.display')) === 'none' && !!(await ev('courtEdit')));

  // B6 右键这条新线 → 改名 / 删除
  const np2 = JSON.parse(await ev(`(()=>{const i=courtData.lines.length-1,l=courtData.lines[i],r=courtPaneRect();
     const x=(l.p1[0]+l.p2[0])/2, y=(l.p1[1]+l.p2[1])/2;
     return JSON.stringify({cx:r.left+x*r.width, cy:r.top+y*r.height, i});})()`));
  await rightClickAt(np2.cx, np2.cy);
  const mt2 = await menuText();
  console.log('  线右键菜单:', mt2);
  check('线右键显示这条线的名字', /右边界/.test(mt2));
  check('线右键有「改名…」「删除这条标线」', /改名/.test(mt2) && /删除/.test(mt2));
  // 改名为已存名字（另一条线）也应被拦
  await menuClick('改名');
  await sleep(150);
  await ev('$("courtNameIn").value="左边线"; $("courtNameOk").click();');
  await sleep(120);
  check('改成内建名被拦（第二道）', /内建标线/.test(await ev('$("courtNameErr").textContent')));
  await ev('$("courtNameCancel").click()');
  await sleep(120);
  await shot('court_after_add.png');

  console.log('\n== C 保存 / 重新加载（服务端规范化） ==');
  await ev('courtMaxSave.click()');
  await sleep(600);
  // 落盘是异步 fetch：最多等 4 s 再看服务端状态
  let saved = '';
  for (let i = 0; i < 8; i++) {
    saved = await ev(`(async()=>{const j=await (await fetch('/api/state'+'?path='+encodeURIComponent(D.path))).json();
       const tr=j.tracks[0]; const c=(tr.courts||[])[0]; return JSON.stringify(c&&c.court.lines.map(l=>({t:l.type,n:l.name||''})));})()`);
    if (/右边界/.test(saved)) break;
    await sleep(500);
  }
  console.log('  服务端存的线:', saved);
  check('服务端保留了自定义线', /右边界/.test(saved));
  await send('Page.reload'); await sleep(2500);
  await waitVideo(); await sleep(1500);
  const afterReload = await ev('JSON.stringify(courtData.lines.map(l=>l.type+":"+(l.name||"")))');
  console.log('  刷新后页面上的线:', afterReload);
  check('刷新后自定义线还在', await ev('courtData.lines.some(l=>l.type==="extra"&&l.name==="右边界")'), afterReload);
  check('内建线名字没丢', await ev('courtData.lines.some(l=>l.type==="left")'));

  // C2 删掉自定义线再存，验证删除能落盘
  await ev('beginCourtEdit(0,0,0,false)');
  await sleep(1000);
  const idx = await ev('courtData.lines.findIndex(l=>l.type==="extra"&&l.name==="右边界")');
  if (idx >= 0) {
    const p = JSON.parse(await ev(`(()=>{const l=courtData.lines[${idx}],r=courtPaneRect();
       return JSON.stringify({cx:r.left+(l.p1[0]+l.p2[0])/2*r.width, cy:r.top+(l.p1[1]+l.p2[1])/2*r.height});})()`));
    await rightClickAt(p.cx, p.cy);
    check('删除这条标线', await menuClick('删除'));
    await sleep(200);
    check('线数回到内建线数', !(await ev('courtData.lines.some(l=>l.type==="extra")')));
    await ev('courtMaxSave.click()');
    await sleep(900);
    const saved2 = await ev(`(async()=>{const j=await (await fetch('/api/state'+'?path='+encodeURIComponent(D.path))).json();
       const c=(j.tracks[0].courts||[])[0]; return JSON.stringify(c&&c.court.lines.map(l=>l.type));})()`);
    console.log('  删除后服务端:', saved2);
    check('删除也落盘了', !/extra/.test(saved2));
  }
  await ev('try{courtCancel(true)}catch(e){}');
  await sleep(300);
  await shot('court_after.png');

  console.log('\n通过 %d / 失败 %d', ok, bad);
  chrome.kill();
  process.exit(bad ? 1 : 0);
})().catch(e => { console.error('测试出错:', e && e.message || e); try { chrome && chrome.kill(); } catch (_) {} process.exit(2); });
