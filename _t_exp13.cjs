/* 丢失轨迹能活多久：为什么张华 57.6 秒捡球会新开号（#5 → #13）。
   用生产代码（从 index.html 抽出的 trackRows）跑，只改「丢失后还能挂多久」这一处。
   用法：node _t_exp13.cjs
*/
const fs = require('fs');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const names = GT.names;
const VAR = 'ylp640_256', F = 30;
const rowsRaw = D.people[VAR];
rowsRaw.forEach((r, f) => r[1].forEach((p, k) => { p.__raw = k; }));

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

const SRC = fs.readFileSync('_t_track_extract.js', 'utf8');
function loadTracker(src){
  const m = {exports: {}};
  new Function('module', 'exports', 'require', src)(m, m.exports, require);
  return m.exports;
}
const BASE = loadTracker(SRC);
const measure = p => {
  const b = p && p.bbox;
  if (!b) return null;
  const fp = BASE.poseFootOf(p, BASE.poseTorso(p));
  const q = toCourt(fp.ix, fp.iy);
  if (!q) return null;
  const qy = toCourt(fp.ix, Math.min(1, fp.iy + 1 / 360));
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: fp.ix, iy: fp.iy,
          mpp: qy ? Math.hypot(q[0] - qy[0], q[1] - qy[1]) : 0, box: b.slice(0, 4)};
};

const OCCFN = `  const gapLimitFor = (tr, infos) => {
    const lb = tr.box;
    if (lb && infos){
      for (const it of infos){
        if (it.box && boxContRatio(lb, it.box) >= OCC_CONT) return MAX_GAP_OCC;
      }
    }
    return MAX_GAP;
  };`;

function variant(name, patch){
  const src = patch(SRC);
  if (src === SRC) throw new Error('没有改动：' + name);
  return [name, loadTracker(src)];
}

const latchFn = `  const gapLimitFor = (tr, infos) => {
    const lb = tr.box;
    if (lb && infos){
      for (const it of infos){
        if (it.box && boxContRatio(lb, it.box) >= OCC_CONT) tr.occ = true;
      }
    }
    return tr.occ ? MAX_GAP_OCC : MAX_GAP;
  };`;

const RUNS = [['现行（丢失 8 帧上限）', BASE]];
RUNS.push(variant('丢失上限 30（不看遮挡）', s => s.replace('const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;',
                                                             'const MAX_STEP = 0.40, MAX_GAP = 30, MAX_GAP_OCC = 30;')));
RUNS.push(variant('遮挡一旦成立就保持 30', s => s.replace(/const gapLimitFor = \(tr, infos\) => \{[\s\S]*?return MAX_GAP;\s*\};/, latchFn)));
RUNS.push(variant('丢失上限 15（0.5 秒）', s => s.replace('const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;',
                                                            'const MAX_STEP = 0.40, MAX_GAP = 15, MAX_GAP_OCC = 30;')));

function run(T, name){
  const R = T.trackRows(rowsRaw.map(r => [r[0], r[1]]), measure, true);
  const frameIds = [];
  for (const [t, cur] of R.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4]) m[e[4].__raw] = e[0];
    frameIds[f] = m;
  }
  return {name, frameIds, R};
}

function cnt(seqs){
  let brk = 0, b8 = 0;
  for (const [, seq] of seqs){
    seq.sort((a, b) => a.f - b.f);
    let cur = null, prevF = null;
    for (const s of seq){
      if (s.id !== cur){
        if (cur != null){ brk++; if (s.f - prevF <= 8) b8++; }
        cur = s.id;
      }
      prevF = s.f;
    }
  }
  return {brk, b8};
}

function poc(R){
  const {frameIds} = R;
  const perId = new Map(), perWho = new Map(), perWhoP = new Map();
  let total = 0, unt = 0, pTotal = 0, pUnt = 0;
  for (let f = 0; f < 5100; f++){
    const ids = frameIds[f] || {}, ds = rowsRaw[f][1];
    const seen = new Set(), rep = new Map();
    for (let k = 0; k < ds.length; k++){
      const w = gtMap[f].get(key(ds[k].bbox));
      if (w == null || w < 0) continue;
      seen.add(w); total++;
      const id = ids[k] == null ? null : ids[k];
      if (id == null){ unt++; continue; }
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (!perId.has(id)) perId.set(id, new Map());
      const rec = perId.get(id);
      rec.set(w, (rec.get(w) || 0) + 1);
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
  for (const [, r] of perId){
    const ws = [...r.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){ nImpure++; nBad += ws.slice(1).reduce((s, [, n]) => s + n, 0); }
  }
  const a = cnt(perWho), b = cnt(perWhoP);
  return {nIds: perId.size, nImpure, nBad, brkD: a.brk, b8D: a.b8,
          brkP: b.brk, b8P: b.b8, cov: (1 - pUnt / Math.max(1, pTotal)) * 100};
}

const OUT = [];
for (const [nm, T] of RUNS){
  const R = run(T);
  const s = poc(R);
  OUT.push([nm, s, R]);
  console.log(nm.padEnd(24) + ' 号 ' + String(s.nIds).padStart(3) +
    '  串扰 ' + s.nImpure + ' 号/' + s.nBad + ' 帧  检测级断点 ' + String(s.brkD).padStart(3) +
    '  人物级断点 ' + String(s.brkP).padStart(3) + ' (≤8帧 ' + s.b8P + ')  覆盖 ' + s.cov.toFixed(1) + '%');
}

/* 张华 57.5~58.2 秒那一段：每种做法给他哪个号 */
const whoZ = GT.names.indexOf('张华');
console.log('\n张华 57.5~58.2 秒拿到的号：');
for (const [nm, , R] of OUT){
  const parts = [];
  for (let f = 1725; f <= 1748; f++){
    const ids = R.frameIds[f] || {}, ds = rowsRaw[f][1];
    for (let k = 0; k < ds.length; k++){
      if (gtMap[f].get(key(ds[k].bbox)) === whoZ && ids[k] != null) parts.push(f + ':#' + ids[k]);
    }
  }
  console.log('  ' + nm.padEnd(24) + (parts.slice(0, 3).join(' ') || '无') + ' … ' +
              (parts.slice(-3).join(' ') || '无') + '  共 ' + parts.length + ' 帧');
}

/* 人物级断点明细：看新增/减少的断点在哪 */
function breaks(R){
  const perWhoP = new Map();
  for (let f = 0; f < 5100; f++){
    const ids = R.frameIds[f] || {}, ds = rowsRaw[f][1], rep = new Map(), seen = new Set();
    for (let k = 0; k < ds.length; k++){
      const w = gtMap[f].get(key(ds[k].bbox));
      if (w == null || w < 0) continue;
      seen.add(w);
      if (ids[k] == null) continue;
      const cur = rep.get(w), sc = ds[k].score || 0;
      if (!cur || sc > cur.sc) rep.set(w, {id: ids[k], sc});
    }
    for (const w of seen) if (rep.has(w)){
      if (!perWhoP.has(w)) perWhoP.set(w, []);
      perWhoP.get(w).push({f, id: rep.get(w).id});
    }
  }
  const out = [];
  for (const [w, seq] of perWhoP){
    seq.sort((a, b) => a.f - b.f);
    for (let n = 1; n < seq.length; n++){
      if (seq[n].id === seq[n - 1].id) continue;
      out.push({who: w, f0: seq[n - 1].f, f1: seq[n].f, id0: seq[n - 1].id, id1: seq[n].id});
    }
  }
  out.sort((a, b) => a.f0 - b.f0);
  return out;
}
for (const [nm, , R] of OUT.slice(1)){
  const bs = breaks(R);
  console.log('\n' + nm + ' 人物级断点（' + bs.length + ' 个）：');
  for (const d of bs) console.log('   ' + names[d.who].padEnd(4) + ' #' + d.id0 + '→#' + d.id1 +
    '  ' + (Math.floor(d.f0 / 30) + ':' + ('0' + ((d.f0 % 30) / 30 * 100).toFixed(0)).slice(-2)) +
    '  gap ' + (d.f1 - d.f0));
}
