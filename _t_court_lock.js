// 验收：内建红线不能改名/删除，自定义线可以
const { spawn } = require('child_process');
const CHROME = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const UD = 'C:\\Users\\guoxi\\AppData\\Local\\Temp\\cdp_lock_' + Date.now();
const BASE = 'http://127.0.0.1:8867';
let chrome = null, ws = null, id = 0; const pend = new Map();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const send = (m, p = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method: m, params: p })); });
const ev = async e => { const r = await send('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true }); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 600)); return r.result.value; };
let pass = 0, fail = 0;
const check = (name, ok, extra) => { if (ok) { pass++; console.log('  [PASS] ' + name + (extra ? '  ' + extra : '')); } else { fail++; console.log('  [FAIL] ' + name + (extra ? '  ' + extra : '')); } };
(async () => {
  chrome = spawn(CHROME, ['--headless=new', '--remote-debugging-port=9422', '--user-data-dir=' + UD,
    '--no-first-run', '--no-default-browser-check', '--mute-audio', '--hide-scrollbars',
    '--window-size=1680,1000', BASE + '/?t=' + Date.now()], { stdio: 'ignore' });
  for (let i = 0; i < 100; i++) {
    try {
      const l = await (await fetch('http://127.0.0.1:9422/json/list')).json();
      const p = l.find(t => t.type === 'page' && t.url.includes('8867'));
      if (p) { ws = new WebSocket(p.webSocketDebuggerUrl); break; }
    } catch (e) {}
    await sleep(300);
  }
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { const q = pend.get(m.id); pend.delete(m.id); m.error ? q.rej(new Error(JSON.stringify(m.error))) : q.res(m.result); } };
  await send('Runtime.enable'); await send('Page.enable');
  for (let i = 0; i < 120; i++) { if (await ev('!!(D.path&&D.duration)').catch(() => false)) break; await sleep(300); }
  if (!(await ev('!!D.path'))){
    await ev(`fetch('/api/open',{method:'POST',headers:{'Content-Type':'application/json'},
       body:JSON.stringify({path:'P:\\\\tracknet\\\\annot.mp4'})}).then(r=>r.json()).then(j=>{applyOpen(j);return 1})`);
    for (let i = 0; i < 80; i++) { if (await ev('!!(D.path&&D.duration)').catch(() => false)) break; await sleep(300); }
  }
  await sleep(1500);
  await ev('beginCourtEdit(0,0,0,false)'); await sleep(1200);
  console.log('标线数:', await ev('courtData.lines.length'));

  // 1. 内建线的右键菜单
  const bi = await ev(`courtData.lines.findIndex(l=>l.type==='left')`);
  const htmlBi = await ev(`(()=>{openCourtLineMenu(400,400,${bi}); return $('menu').innerText;})()`);
  check('内建线菜单不含「改名…」这一项', !htmlBi.includes('改名…'));
  check('内建线菜单不含「删除这条标线」这一项', !htmlBi.includes('删除这条标线'));
  check('内建线菜单有说明', htmlBi.includes('不能改名或删除'), JSON.stringify(htmlBi.replace(/\n/g, ' / ')));
  await ev('$("menu").style.display="none"; 1');

  // 2. 直接调函数也必须被拦
  const n0 = await ev('courtData.lines.length');
  await ev(`deleteCourtLine(${bi}); 1`); await sleep(200);
  check('直接调 deleteCourtLine 删不掉内建线', (await ev('courtData.lines.length')) === n0,
        'now=' + await ev('courtData.lines.length'));
  await ev(`openCourtRename(${bi}); 1`); await sleep(200);
  check('直接调 openCourtRename 打不开改名框',
        (await ev('getComputedStyle($("courtNameBox")).display')) === 'none');
  const nm0 = await ev(`courtData.lines[${bi}].name || ''`);
  check('内建线名字没被改', nm0 === '');

  // 3. 自定义线：可以改名、可以删除
  await ev(`courtData.lines.push({p1:[0.3,0.5],p2:[0.7,0.5],type:'extra',name:'测试线'});
            courtSel=courtData.lines.length-1; roiLayout(); 1`);
  const ei = await ev('courtData.lines.length-1');
  const htmlEx = await ev(`(()=>{openCourtLineMenu(400,400,${ei}); return $('menu').innerText;})()`);
  check('自定义线菜单有「改名…」', htmlEx.includes('改名'));
  check('自定义线菜单有「删除」', htmlEx.includes('删除'));
  check('自定义线菜单没有内建说明', !htmlEx.includes('不能改名或删除'));
  await ev('$("menu").style.display="none"; 1');
  await ev(`openCourtRename(${ei}); 1`); await sleep(200);
  check('自定义线能打开改名框',
        (await ev('getComputedStyle($("courtNameBox")).display')) !== 'none');
  const why = await ev(`(()=>{ $('courtNameIn').value='左边界2'; commitCourtRename(); return courtData.lines[${ei}].name; })()`);
  check('自定义线改名成功', why === '左边界2', 'name=' + why);
  const n1 = await ev('courtData.lines.length');
  await ev(`deleteCourtLine(${ei}); 1`); await sleep(200);
  check('自定义线能删除', (await ev('courtData.lines.length')) === n1 - 1);

  // 4. 撞内建名仍然被拦
  await ev(`courtData.lines.push({p1:[0.3,0.6],p2:[0.7,0.6],type:'extra',name:'线2'}); 1`);
  const ei2 = await ev('courtData.lines.length-1');
  await ev(`openCourtRename(${ei2}); 1`); await sleep(150);
  const errTxt = await ev(`(()=>{ $('courtNameIn').value='左边线'; commitCourtRename(); return $('courtNameErr').textContent; })()`);
  check('自定义线不能占用内建名', errTxt.includes('内建标线'), JSON.stringify(errTxt));
  await ev('closeCourtRename(); 1');

  await ev('courtCancel(true); 1'); await sleep(300);
  console.log('\n通过 ' + pass + ' / 失败 ' + fail);
  chrome.kill(); process.exit(fail ? 1 : 0);
})().catch(e => { console.error('出错:', e && e.message); try { chrome && chrome.kill(); } catch (_) {} process.exit(2); });
