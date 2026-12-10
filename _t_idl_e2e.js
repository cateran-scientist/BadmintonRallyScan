// 端到端验收（全新浏览器 profile + 空标注文件）：模拟用户从零开始标一条轨迹。
const PORT = 9334;
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function wsUrl(){
  for (let i = 0; i < 40; i++){
    try{
      const js = await (await fetch('http://127.0.0.1:' + PORT + '/json')).json();
      const p = js.find(t => t.type === 'page' && t.url.indexOf('127.0.0.1') >= 0);
      if (p && p.webSocketDebuggerUrl) return p.webSocketDebuggerUrl;
    }catch(e){}
    await sleep(300);
  }
  throw new Error('CDP 连不上');
}
(async () => {
  const ws = new WebSocket(await wsUrl());
  let id = 0; const wait = new Map();
  ws.addEventListener('message', ev => { const m = JSON.parse(ev.data);
    if (m.id && wait.has(m.id)){ wait.get(m.id)(m); wait.delete(m.id); } });
  await new Promise(r => ws.addEventListener('open', r));
  const send = (m2, pr) => new Promise(res => { const i = ++id; wait.set(i, res);
    ws.send(JSON.stringify({id:i, method:m2, params: pr||{}})); });
  const ev = async e => {
    const r = await send('Runtime.evaluate', {expression:e, awaitPromise:true, returnByValue:true});
    if (r.result && r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails));
    return r.result.result.value; };
  await send('Runtime.enable'); await send('Page.enable');
  const fails = [];
  const ok = (n, c, x) => { console.log((c ? 'PASS  ' : 'FAIL  ') + n + (x === undefined ? '' : '  → ' + x));
                            if (!c) fails.push(n); };

  await sleep(3000);
  for (let i = 0; i < 40; i++){ if (await ev('typeof IDL!=="undefined" && IDL.ready')) break; await sleep(300); }

  const s = await ev(`JSON.stringify({ready:IDL.ready, err:IDL.err, step:IDL.step,
     sel:$('idStep').value, n:IDL.ids.length, total:IDL.total, cur:IDL.cur,
     lanes:Object.keys(IDL.lanes).length, folded:$('idbox').classList.contains('folded'),
     diskOK:IDL.diskOK})`);
  console.log('首屏：' + s);
  const o = JSON.parse(s);
  ok('首次打开：45 号 / 18642 框全载入', o.ready && o.n === 45 && o.total === 18642);
  ok('8 条轨道', o.lanes === 8, o.lanes);
  ok('面板默认展开', o.folded === false);
  ok('步长 = 1 秒且下拉框一致', o.step === 30 && o.sel === '30', o.step + ' / ' + o.sel);
  ok('当前轨迹 = 最小的号 #1', o.cur === 1, o.cur);
  ok('磁盘还是空的（首次运行）', o.diskOK === false, o.diskOK);

  // 当前轨迹那一行应该铺着 #1 的格子，且格子有宽度
  const lane0 = await ev(`(() => { const st = IDL.lanes[-1].strip;
     const cs = [...st.querySelectorAll('.idcell')];
     return JSON.stringify({n:cs.length, w:cs.length?cs[0].getBoundingClientRect().width:0,
       label:IDL.lanes[-1].i2.textContent, seg:st.querySelector('.idseg').textContent}); })()`);
  console.log('当前轨迹行：' + lane0);
  const l0 = JSON.parse(lane0);
  ok('当前轨迹行铺满 #1 的缩略图', l0.n >= 18, l0.n + ' 格，' + l0.label);
  ok('格子有宽度（不会塌成 0）', l0.w === 26, l0.w + ' px');
  ok('段标签写着追踪号与起始时间', /^#1 /.test(l0.seg), l0.seg);

  // 模拟：右键 #1 中间某一格 → 选「人物1」
  const act = await ev(`(() => {
     const id = IDL.cur, fs = IDL.byId[id];
     const f = fs[Math.floor(fs.length*0.4)];
     idAssign(id, f, 0);
     return JSON.stringify({id, f, segs:IDL.assign[id], cur:IDL.cur,
       p1:IDL.lanes[0].i2.textContent, curLane:IDL.lanes[-1].i2.textContent}); })()`);
  console.log('切一刀：' + act);
  const a = JSON.parse(act);
  ok('前半留在当前轨迹 / 后半归人物1', a.segs.length === 2 && a.segs[0].who === -1 && a.segs[1].who === 0);
  ok('人物1 行显示格数与时长', /格/.test(a.p1) && !/还空着/.test(a.p1), a.p1);

  // 再把当前轨迹剩下的前半整条给人物2 → 当前轨迹应推进到 #2
  const adv = await ev(`(() => {
     const id = IDL.cur, f = IDL.byId[id][0];
     idAssign(id, f, 1);
     return JSON.stringify({cur:IDL.cur, left:(IDL.assign[id]||[]).filter(s=>s.who===-1).length,
       p2:IDL.lanes[1].i2.textContent}); })()`);
  console.log('整条转走：' + adv);
  const d = JSON.parse(adv);
  ok('#1 标完后当前轨迹推进到 #2', d.cur === 2 && d.left === 0, d.cur);
  ok('人物2 行拿到前半段', /格/.test(d.p2), d.p2);

  // 自动保存：磁盘文件应已出现（首次运行 → 现在应变成可用）
  await sleep(1200);
  const sav = await ev(`(async () => {
     const j = await (await fetch('/api/identity_labels?variant=' + IDL_VARIANT)).json();
     return JSON.stringify({ok:!!(j&&j.ok), tracks:j&&j.data?Object.keys(j.data.assign).length:0,
       step:j&&j.data?j.data.step:null, diskOK:IDL.diskOK, meta:$('idmeta').textContent}); })()`);
  console.log('保存：' + sav);
  const sv = JSON.parse(sav);
  ok('磁盘自动出现并写入成功', sv.ok && sv.tracks > 0, sv.tracks + ' 条号');
  ok('表头显示磁盘已存 / 已标完 1/45', /已标完 1\/45/.test(sv.meta), sv.meta);

  // 改名后重建轨道，名字要留在磁盘里
  await ev(`(() => { window.prompt = () => '甲选手'; idRename(0); return 1; })()`);
  await sleep(900);
  const nm = await ev(`(async () => { const j = await (await fetch('/api/identity_labels?variant=' + IDL_VARIANT)).json();
     return JSON.stringify({name:j.data.names[0], lane:$('idlanes').children[1].querySelector('b').textContent}); })()`);
  ok('改名同时进轨道标题和磁盘', JSON.parse(nm).name === '甲选手', nm);

  // 刷新一次，确认能恢复
  await send('Page.navigate', {url: 'http://127.0.0.1:8867/'});
  await sleep(4000);
  for (let i = 0; i < 40; i++){ if (await ev('typeof IDL!=="undefined" && IDL.ready')) break; await sleep(300); }
  const re = await ev(`JSON.stringify({cur:IDL.cur, name:IDL.names[0], p1:IDL.lanes[0].i2.textContent,
     a1:IDL.assign[1], step:IDL.step})`);
  console.log('刷新后：' + re);
  const r2 = JSON.parse(re);
  ok('刷新后标注原样恢复', r2.cur === 2 && r2.name === '甲选手' && /格/.test(r2.p1),
     '当前 #' + r2.cur + ' / ' + r2.name + ' / ' + r2.p1);

  const shot = await send('Page.captureScreenshot', {format:'png'});
  require('fs').writeFileSync('P:/tracknet/sig/idl_shot_final.png', Buffer.from(shot.result.data, 'base64'));
  console.log(fails.length ? ('失败 ' + fails.length + '：' + fails.join('、')) : '全部通过');
  ws.close();
  process.exit(fails.length ? 1 : 0);
})().catch(e => { console.error('崩了：', e.message); process.exit(2); });
