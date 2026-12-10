/* 只读实验：把去重口径对齐 README（包含度 >0.5 才比骨架；躯干算不出时与同帧任何框包含度 <0.60 才保留），
   看追踪指标怎么变。用法：node _tmp_exp_readme.cjs
   不写 sig/ / labels/ / 项目文件。
*/
const fs = require('fs');
const V2 = require('./_tmp_track_v2_readme.js');
const OLD = require('./_t_track_extract_old.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('_exp/pose_exp_results.json', 'utf8'));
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

const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = OLD.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q = toCourt(ft[0], ft[1]);
  if (!q) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], box: b.slice(0, 4)};
};
function runNew(cfg){
  const rows = rowsRaw.map(r => [r[0], r[1]]);
  const R = V2.trackRows2(rows, measure, Object.assign({reproj: (ix, iy) => toCourt(ix, iy)}, cfg));
  const frameIds = [];
  for (const [t, cur] of R.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4]) m[e[4].__raw] = e[0];
    frameIds[f] = m;
  }
  return {frameIds, rowsRaw, R};
}

const CFG = {
  base:   {BIRTH: 0.35, CONT: 0.85, STRICT: 0, DROP_NT: 1},
  cont05: {BIRTH: 0.35, CONT: 0.50, STRICT: 1, DROP_NT: 1},
  nt60:   {BIRTH: 0.35, CONT: 0.85, STRICT: 0, DROP_NT: 0, NT_CONT: 0.60, NT_ANY: 1},
  readme: {BIRTH: 0.35, CONT: 0.50, STRICT: 1, DROP_NT: 0, NT_CONT: 0.60, NT_ANY: 1},
  nt60keep: {BIRTH: 0.35, CONT: 0.85, STRICT: 0, DROP_NT: 0, NT_CONT: 0.60, NT_ANY: 0},
};
const RUNS = [];
const add = (nm, cfg) => RUNS.push([nm, runNew(cfg), cfg]);
add('现行（≥0.85 + 无躯干直接丢）', CFG.base);
add('只改门槛：包含度 >0.5', CFG.cont05);
add('只改无躯干：任何框 ≥0.60 丢', CFG.nt60);
add('README 全口径（>0.5 + 0.60）', CFG.readme);
add('对照：无躯干只比已保留框 0.60', CFG.nt60keep);

const pad = (v, n) => String(v).padStart(n);
console.log('方案                              号数 串扰号 串扰帧 | 检测级断点 ≤8 段 | 人物级断点 ≤8 段 | 未给号');
for (const [nm, R] of RUNS){
  const s = poc(R, 0, 5100);
  console.log(nm.padEnd(30) + pad(s.nIds, 5) + pad(s.nImpure, 6) + pad(s.nBad, 7) +
    ' |' + pad(s.brkD, 9) + pad(s.b8D, 4) + pad(s.nSegD, 4) +
    ' |' + pad(s.brkP, 9) + pad(s.b8P, 4) + pad(s.nSegP, 4) +
    ' |' + pad(s.pUnt, 4) + '/' + s.pTotal + pad(((1 - s.pUnt / Math.max(1, s.pTotal)) * 100).toFixed(1) + '%', 8));
}

/* 去重内部的账：每种口径杀了多少、为什么杀、留了几个无躯干框 */
console.log('\n=== 去重明细（全 5100 帧）===');
for (const [nm, , cfg] of RUNS){
  const thr = {CONT: cfg.CONT, TRANS: 0.06, SHAPE: 0.12, DROP_NT: cfg.DROP_NT,
               NT_CONT: cfg.NT_CONT, NT_ANY: cfg.NT_ANY, STRICT: cfg.STRICT};
  const why = {};
  let keptNT = 0, nAll = 0, nKeep = 0;
  for (let f = 0; f < rowsRaw.length; f++){
    const ds = rowsRaw[f][1];
    nAll += ds.length;
    const r = V2.dedupFrame(ds, thr);
    nKeep += r.keep.length;
    for (const k of r.killed) why[k.why] = (why[k.why] || 0) + 1;
    for (const p of r.keep) if (!V2.torsoOf(p)) keptNT++;
  }
  console.log(nm.padEnd(30) + ' 框 %d → 留 %d；杀 ' + JSON.stringify(why) + '；保留的无躯干框 %d',
              nAll, nKeep, keptNT);
}

/* README 全口径下：被保留 / 被丢弃的无躯干框分别是谁 */
{
  const cfg = CFG.readme;
  const thr = {CONT: cfg.CONT, TRANS: 0.06, SHAPE: 0.12, DROP_NT: cfg.DROP_NT,
               NT_CONT: cfg.NT_CONT, NT_ANY: cfg.NT_ANY, STRICT: cfg.STRICT};
  const kept = [], dropped = [];
  for (let f = 0; f < rowsRaw.length; f++){
    const ds = rowsRaw[f][1];
    const r = V2.dedupFrame(ds, thr);
    const keptSet = new Set(r.keep);
    for (const p of ds){
      if (V2.torsoOf(p)) continue;
      const w = gtMap[f].get(key(p.bbox));
      const rec = {f, t: +(f / 30).toFixed(2), who: w == null ? null : names[w] ?? w, score: p.score,
                   h: +((p.bbox[3] - p.bbox[1]) * 360).toFixed(1)};
      (keptSet.has(p) ? kept : dropped).push(rec);
    }
  }
  console.log('\nREADME 口径：保留无躯干框 %d 个，丢弃 %d 个', kept.length, dropped.length);
  console.log('  保留：' + kept.map(k => k.t + 's(' + (k.who ?? '未标') + ',h' + k.h + ')').join(' '));
  console.log('  丢弃：' + dropped.map(k => k.t + 's(' + (k.who ?? '未标') + ',h' + k.h + ')').join(' '));
}
