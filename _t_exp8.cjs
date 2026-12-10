/* 留出验证：前 2:00（0~3599 帧）用来选门槛，后 0:50（3600~5099 帧）只验不调。
   看「出生分数门 0.30」在后 50 秒是不是也一样有效。
   用法：node _t_exp8.cjs
*/
const fs = require('fs');
const src0 = fs.readFileSync('_t_track_extract.js', 'utf8').replace(/\r\n/g, '\n');

function build(birth){
  let s = src0;
  if (birth > 0){
    const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
    if (!s.includes(A4)) throw new Error('anchor missing');
    s = s.replace(A4, `if (it.p.score == null || it.p.score < CFG.birthMin) continue;
      ${A4}`);
  }
  const p = './_t_track_exp8.js';
  fs.writeFileSync(p, s);
  delete require.cache[require.resolve(p)];
  return require(p);
}

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const names = GT.names;
const F = 30, VAR = 'ylp640_256';
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const key = b => b.map(x => x.toFixed(6)).join(',');
const gtMap = GT.frames.map(list => {
  const m = new Map();
  for (const d of list) m.set(key(d.bbox), d.who);
  return m;
});

function run(birth){
  globalThis.CFG = {birthMin: birth};
  const M = build(birth);
  const rowsRaw = D.people[VAR];
  const rows = rowsRaw.map(r => [r[0], r[1]]);
  const objIndex = new Map();
  rows.forEach((row, f) => row[1].forEach((p, k) => objIndex.set(p, k)));
  const measure = p => {
    const b = p && p.bbox;
    if (!b || b.length < 4) return null;
    const ft = M.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
    const q0 = applyH(HI.Hg, ft[0] * 640, ft[1] * 360);
    if (!q0) return null;
    const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
    if (!q.every(isFinite)) return null;
    if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
    return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], box: b.slice(0, 4)};
  };
  const r = M.trackRows(rows, measure, true);
  const frameIds = [];
  for (const [t, cur] of r.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4] && objIndex.has(e[4])) m[objIndex.get(e[4])] = e[0];
    frameIds[f] = m;
  }
  return {r, frameIds, rowsRaw};
}

function seg(birth, f0, f1){
  const {r, frameIds, rowsRaw} = run(birth);
  const perId = new Map(), perWho = new Map();
  let total = 0, untracked = 0;
  for (let f = f0; f < f1; f++){
    const ids = frameIds[f] || {};
    for (let k = 0; k < rowsRaw[f][1].length; k++){
      const w = gtMap[f].get(key(rowsRaw[f][1][k].bbox));
      if (w == null || w < 0) continue;
      total++;
      const id = ids[k] == null ? null : ids[k];
      if (id == null) untracked++;
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (id == null) continue;
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0});
      const rec = perId.get(id);
      rec.n++; rec.who.set(w, (rec.who.get(w) || 0) + 1);
    }
  }
  let nImpure = 0, nBad = 0;
  for (const [, rec] of perId){
    const ws = [...rec.who.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){ nImpure++; nBad += ws.slice(1).reduce((s, [, n]) => s + n, 0); }
  }
  let nSeg = 0, brk = 0, b8 = 0;
  for (const [, seq] of perWho){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let prev = null;
    for (const s of seq){
      if (!prev || s.id !== prev.id){
        if (prev && s.f - prev.f <= 8) b8++;
        if (prev) brk++;
        if (s.id != null) ids.add(s.id);
      }
      prev = s;
    }
    nSeg += ids.size;
  }
  return {nIds: perId.size, nImpure, nBad, nSeg, brk, b8, untracked, total};
}

const SEGS = [['前 2:00（选门槛用）', 0, 3600], ['后 0:50（只验不调）', 3600, 5100]];
for (const [nm, a, b] of SEGS){
  const base = seg(0, a, b);
  const bt = seg(0.30, a, b);
  console.log('\n' + nm);
  console.log('           号数  串扰号 串扰帧  段数  断点  ≤8帧  未给号/可标帧');
  for (const [tag, s] of [['基线', base], ['出生0.30', bt]]){
    console.log('  ' + tag.padEnd(9) + String(s.nIds).padStart(4) + String(s.nImpure).padStart(7) +
      String(s.nBad).padStart(7) + String(s.nSeg).padStart(7) + String(s.brk).padStart(6) +
      String(s.b8).padStart(6) + '   ' + s.untracked + '/' + s.total);
  }
}
