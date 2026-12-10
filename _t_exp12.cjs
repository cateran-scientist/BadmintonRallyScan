/* 新追踪流程实验台（2026-12-09 用户拍板后）：去重前置 → 候选脚点带来源 → tri 预测 →
   代价=距离+概率偏置 → 匈牙利 → 出生门。
   对比基线（现行生产 trackRows）与各参数组合；先报「去重杀框对不对」，再报轨迹指标。
   用法：node _t_exp12.cjs
*/
const fs = require('fs');
const V2 = require('./_t_track_v2.js');
const OLD = require('./_t_track_extract_old.js');   /* 基线=改造前存档 */

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const names = GT.names;
const F = 30, VAR = 'ylp640_256';
const rowsRaw = D.people[VAR];
for (let f = 0; f < rowsRaw.length; f++)
  rowsRaw[f][1].forEach((p, k) => { p.__raw = k; });

const key = b => b.map(x => x.toFixed(6)).join(',');
const gtMap = GT.frames.map(list => {
  const m = new Map();
  for (const d of list) m.set(key(d.bbox), d.who);
  return m;
});
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const toCourt = (ix, iy) => {
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(isFinite)) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return q;
};

/* ---------- ① 先验去重：杀框对不对 ---------- */
{
  let nKill = 0, nSkel = 0, nTorso = 0, okSkel = 0, badSkel = 0, okTorso = 0, badTorso = 0;
  const badList = [];
  for (let f = 0; f < rowsRaw.length; f++){
    const ds = rowsRaw[f][1];
    const r = V2.dedupFrame(ds);
    for (const k of r.killed){
      nKill++;
      const w0 = gtMap[f].get(key(k.p.bbox));
      const w1 = k.by ? gtMap[f].get(key(k.by.bbox)) : null;
      if (k.why === 'no_torso'){
        nTorso++;
        if (w0 != null && w0 >= 0) { okTorso++; } else badTorso++;
        if (w0 != null && w0 >= 0) badList.push({f, why: k.why, who: w0, sc: k.p.score});
      } else if (k.why === 'skel'){
        nSkel++;
        if (w0 != null && w1 != null && w0 === w1 && w0 >= 0) okSkel++;
        else { badSkel++; badList.push({f, why: k.why, who0: w0, who1: w1, sc: k.p.score,
                                        scBy: k.by.score, trans: k.trans, shape: k.shape, shared: k.shared}); }
      }
    }
  }
  console.log('=== 去重核对（真值判对错）===');
  console.log('共杀 %d 框：骨架判据 %d，躯干算不出 %d', nKill, nSkel, nTorso);
  console.log('  骨架杀：杀对（同一个人）%d  杀错 %d', okSkel, badSkel);
  console.log('  躯干算不出被丢：真人 %d  非真人/未归人 %d  ← 这是「直接丢弃」的代价', okTorso, badTorso);
  const byWho = {};
  for (const b of badList) if (b.why === 'no_torso') byWho[names[b.who]] = (byWho[names[b.who]] || 0) + 1;
  if (Object.keys(byWho).length) console.log('  被丢的真人是：', JSON.stringify(byWho));
  for (const b of badList.filter(x => x.why === 'skel').slice(0, 8))
    console.log('    ★杀错 %s 杀的是 %s/%s 分 %.2f/%.2f 平移 %.3f 形状 %.3f 共点 %d',
      (b.f / 30).toFixed(2) + 's', names[b.who0] ?? b.who0, names[b.who1] ?? b.who1,
      b.sc, b.scBy, b.trans, b.shape, b.shared);
  fs.writeFileSync('_t_dedup_bad.json', JSON.stringify(badList));
}

/* ---------- ② 指标 ---------- */
function cnt(seqs){
  let brk = 0, b8 = 0, b30 = 0, nSeg = 0;
  for (const [, seq] of seqs){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let cur = null, prevF = null;
    for (const s of seq){
      if (s.id !== cur){
        if (cur != null){
          brk++;
          const g = s.f - prevF;
          if (g <= 8) b8++; else if (g <= 30) b30++;
        }
        cur = s.id; ids.add(s.id);
      }
      prevF = s.f;
    }
    nSeg += ids.size;
  }
  return {brk, b8, b30, nSeg};
}
function poc(R, f0, f1){
  const {frameIds, rowsRaw} = R;
  const perId = new Map(), perWho = new Map(), perWhoP = new Map();
  let total = 0, unt = 0, pTotal = 0, pUnt = 0;
  for (let f = f0; f < f1; f++){
    const ids = frameIds[f] || {};
    const ds = rowsRaw[f][1];
    const seen = new Set(), rep = new Map();
    for (let k = 0; k < ds.length; k++){
      const w = gtMap[f].get(key(ds[k].bbox));
      if (w == null || w < 0) continue;
      seen.add(w); total++;
      const id = ids[k] == null ? null : ids[k];
      if (id == null){ unt++; continue; }
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0});
      const rec = perId.get(id);
      rec.n++; rec.who.set(w, (rec.who.get(w) || 0) + 1);
      const cur = rep.get(w), sc = ds[k].score || 0;
      if (!cur || sc > cur.sc) rep.set(w, {id, sc});
    }
    for (const w of seen){
      pTotal++;
      if (!rep.has(w)){ pUnt++; continue; }
      if (!perWhoP.has(w)) perWhoP.set(w, []);
      perWhoP.get(w).push({f, id: rep.get(w).id});
    }
  }
  let nImpure = 0, nBad = 0;
  for (const [, rec] of perId){
    const ws = [...rec.who.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){ nImpure++; nBad += ws.slice(1).reduce((s, [, n]) => s + n, 0); }
  }
  const a = cnt(perWho), b = cnt(perWhoP);
  return {nIds: perId.size, nImpure, nBad,
          brkD: a.brk, b8D: a.b8, b30D: a.b30, nSegD: a.nSeg,
          brkP: b.brk, b8P: b.b8, b30P: b.b30, nSegP: b.nSeg,
          total, unt, pTotal, pUnt};
}

/* ---------- ③ 跑基线 / 新流程 ---------- */
const measureOld = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = OLD.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q = toCourt(ft[0], ft[1]);
  if (!q) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], box: b.slice(0, 4)};
};

function runOld(){
  const rows = rowsRaw.map(r => [r[0], r[1]]);
  const R = OLD.trackRows(rows, measureOld, true);
  const frameIds = [];
  for (const [t, cur] of R.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4]) m[e[4].__raw] = e[0];
    frameIds[f] = m;
  }
  return {frameIds, rowsRaw, R};
}

function runNew(cfg){
  let nMissFoot = 0;
  const measure = p => {
    const b = p && p.bbox;
    if (!b || b.length < 4) return null;
    /* 老口径只用来给「踝可见」的框定位；踝缺失的框在 trackRows2 里用骨架估的脚点替换 */
    const ft = OLD.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
    const q = toCourt(ft[0], ft[1]);
    if (!q) return null;
    return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], box: b.slice(0, 4)};
  };
  const rows = rowsRaw.map(r => [r[0], r[1]]);
  const R = V2.trackRows2(rows, measure, Object.assign({
    reproj: (ix, iy) => toCourt(ix, iy)
  }, cfg));
  const frameIds = [];
  for (const [t, cur] of R.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4]) m[e[4].__raw] = e[0];
    frameIds[f] = m;
  }
  return {frameIds, rowsRaw, R, nMissFoot};
}

const RUNS = [];
function add(nm, fn){ RUNS.push([nm, fn()]); }

/* ⚠️ 基线跑的是**改造前**的 trackRows（_t_track_extract_old.js），但真值 _t_gt.json 已是
   去重/出生门之后的那一版（18555 个框）⇒ 基线这一行的数字会比任务书里的 45/59/121 小。
   任务书那张表的基线是用旧真值（18646）量的，别拿这里的基线行当交付数字。 */
add('基线（现行生产）', runOld);
add('新流程 门0.35 偏置0.05', () => runNew({BIRTH: 0.35, PW: 0.05}));
add('新流程 门0.35 偏置0.10', () => runNew({BIRTH: 0.35, PW: 0.10}));
add('新流程 门0.35 偏置0.25', () => runNew({BIRTH: 0.35, PW: 0.25}));
add('新流程 门0.35 偏置0', () => runNew({BIRTH: 0.35, PW: 0}));
add('新流程 门0 偏置0.05', () => runNew({BIRTH: 0, PW: 0.05}));
add('新流程 门0.30 偏置0.05', () => runNew({BIRTH: 0.30, PW: 0.05}));
add('新流程 门0.40 偏置0.05', () => runNew({BIRTH: 0.40, PW: 0.05}));
add('新流程 不做去重', () => runNew({BIRTH: 0.35, PW: 0.05, DEDUP: 0}));
add('新流程 关重连', () => runNew({BIRTH: 0.35, PW: 0.05, RELINK: 0}));
add('新流程 无躯干保留', () => runNew({BIRTH: 0.35, PW: 0.05, DROP_NT: 0}));
add('新流程 包含门0.60', () => runNew({BIRTH: 0.35, PW: 0.05, CONT: 0.60}));
add('新流程 包含门0.70', () => runNew({BIRTH: 0.35, PW: 0.05, CONT: 0.70}));
add('新流程 判据放宽 0.08/0.15', () => runNew({BIRTH: 0.35, PW: 0.05, TRANS: 0.08, SHAPE: 0.15}));
add('新流程 判据收紧 0.05/0.10', () => runNew({BIRTH: 0.35, PW: 0.05, TRANS: 0.05, SHAPE: 0.10}));
add('新流程 噪声容差0', () => runNew({BIRTH: 0.35, PW: 0.05, GATE_PX: 0}));
add('新流程 噪声容差1.4px', () => runNew({BIRTH: 0.35, PW: 0.05}));
add('新流程 噪声容差4.2px', () => runNew({BIRTH: 0.35, PW: 0.05, GATE_PX: 4.2}));

const pad = (v, n) => String(v).padStart(n);
console.log('\n全片 2:50（0~5099 帧）');
console.log('方案                       号数 杀框 躯体 串扰号 串扰帧 | 检测级断点 ≤8 段 | 人物级断点 ≤8 段 | 人-帧未给号');
for (const [nm, R] of RUNS){
  const s = poc(R, 0, 5100);
  const r = R.R;
  console.log(nm.padEnd(24) + pad(s.nIds, 5) + pad(r.nDedup ?? '-', 5) + pad(r.nNoTorso ?? '-', 5) +
    pad(s.nImpure, 6) + pad(s.nBad, 5) +
    '  |' + pad(s.brkD, 6) + pad(s.b8D, 4) + pad(s.nSegD, 4) +
    '  |' + pad(s.brkP, 6) + pad(s.b8P, 4) + pad(s.nSegP, 4) +
    '  |' + pad(s.pUnt, 5) + '/' + s.pTotal + pad(((1 - s.pUnt / Math.max(1, s.pTotal)) * 100).toFixed(1) + '%', 8));
}

const WINS = [['前 2:00', 0, 3600], ['后 0:50', 3600, 5100]];
for (const [wn, a, b] of WINS){
  console.log('\n' + wn + '  方案                   号数 串扰号 串扰帧 人断点 ≤8帧 段  覆盖');
  for (const [nm, R] of RUNS){
    const s = poc(R, a, b);
    console.log('       ' + nm.padEnd(22) + pad(s.nIds, 5) + pad(s.nImpure, 6) + pad(s.nBad, 5) +
      pad(s.brkP, 7) + pad(s.b8P, 5) + pad(s.nSegP, 4) + '  ' +
      ((1 - s.pUnt / Math.max(1, s.pTotal)) * 100).toFixed(1) + '%');
  }
}

/* 推荐方案的人物级断点明细（缺口里是「没检出」还是「检出没号」） */
{
  const nm = '新流程 门0.35 偏置0.05';
  const R = RUNS.find(x => x[0] === nm)[1];
  const perWhoP = new Map();
  for (let f = 0; f < 5100; f++){
    const ids = R.frameIds[f] || {}, ds = rowsRaw[f][1], rep = new Map(), seen = new Set();
    for (let k = 0; k < ds.length; k++){
      const w = gtMap[f].get(key(ds[k].bbox));
      if (w == null || w < 0) continue;
      seen.add(w);
      if (ids[k] == null) continue;
      const cur = rep.get(w), sc = ds[k].score || 0;
      if (!cur || sc > cur.sc) rep.set(w, {id: ids[k], sc, k});
    }
    for (const w of seen) if (rep.has(w)){
      if (!perWhoP.has(w)) perWhoP.set(w, []);
      const r = rep.get(w);
      perWhoP.get(w).push({f, id: r.id, sc: r.sc, k: r.k});
    }
  }
  const list = [];
  for (const [w, seq] of perWhoP){
    seq.sort((a, b) => a.f - b.f);
    for (let n = 1; n < seq.length; n++){
      if (seq[n].id === seq[n - 1].id) continue;
      let nNoDet = 0, nNoId = 0;
      for (let f = seq[n - 1].f + 1; f < seq[n].f; f++){
        const ds = rowsRaw[f][1] || [];
        let has = false;
        for (const d of ds){ const ww = gtMap[f].get(key(d.bbox)); if (ww === w){ has = true; break; } }
        if (has) nNoId++; else nNoDet++;
      }
      list.push({who: w, f0: seq[n - 1].f, f1: seq[n].f, id0: seq[n - 1].id, id1: seq[n].id,
                 nNoDet, nNoId});
    }
  }
  list.sort((a, b) => a.f0 - b.f0);
  console.log('\n=== ' + nm + ' 人物级断点明细（' + list.length + ' 个）===');
  for (const d of list)
    console.log('  ' + names[d.who].padEnd(4) + ' #' + d.id0 + '→#' + d.id1 + '  ' +
      (d.f0 / 30).toFixed(2) + 's  gap ' + String(d.f1 - d.f0).padStart(3) +
      '  缺口里 无人检出 ' + d.nNoDet + ' / 有检出没号 ' + d.nNoId);
}
