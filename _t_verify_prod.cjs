/* 校验「页面里真正跑的那份代码」(_t_track_extract.js，从 index.html 原样抽出)
   跑出来的号，必须和实验台 _t_track_v2 的定稿结果一模一样。
   用法：node _t_verify_prod.cjs
*/
const fs = require('fs');
const PROD = require('./_t_track_extract.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const rowsRaw = D.people['ylp640_256'];
rowsRaw.forEach((r, f) => r[1].forEach((p, k) => { p.__raw = k; }));
const key = b => b.map(x => x.toFixed(6)).join(',');
const gtMap = GT.frames.map(L => {
  const m = new Map();
  for (const d of L) m.set(key(d.bbox), d.who);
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
/* 与 index.html 的 ensureVariantTracks 完全同构 */
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = PROD.poseFootOf(p, PROD.poseTorso(p));
  const ix = ft.ix, iy = ft.iy;
  const q = toCourt(ix, iy);
  if (!q) return null;
  const qy = toCourt(ix, Math.min(1, iy + 1 / 360));
  const mpp = qy ? Math.hypot(q[0] - qy[0], q[1] - qy[1]) : 0;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy, mpp,
          box: [b[0], b[1], b[2], b[3]]};
};
const R = PROD.trackRows(rowsRaw.map(r => [r[0], r[1]]), measure, true);
const ids = [];
for (const [t, cur] of R.tracks){
  const f = Math.round(t * 30), m = {};
  for (const e of cur) if (e[4]) m[e[4].__raw] = e[0];
  ids[f] = m;
}
const perId = new Map(), perWho = new Map();
let unt = 0, tot = 0;
for (let f = 0; f < 5100; f++){
  const m = ids[f] || {}, ds = rowsRaw[f][1];
  for (let k = 0; k < ds.length; k++){
    const w = gtMap[f].get(key(ds[k].bbox));
    if (w == null || w < 0) continue;
    if (ds[k].__drop) continue;                 /* 去重丢掉的框不算「没给号」 */
    tot++;
    if (!perWho.has(w)) perWho.set(w, []);
    if (m[k] == null){ unt++; continue; }
    perWho.get(w).push({f, id: m[k]});
    if (!perId.has(m[k])) perId.set(m[k], new Map());
    const r = perId.get(m[k]);
    r.set(w, (r.get(w) || 0) + 1);
  }
}
let imp = 0, bad = 0;
for (const [, r] of perId){
  const ws = [...r.entries()].filter(x => x[1] >= 2);
  if (ws.length >= 2){ imp++; bad += ws.slice(1).reduce((s, x) => s + x[1], 0); }
}
let brk = 0, b8 = 0;
for (const [, seq] of perWho){
  seq.sort((a, b) => a.f - b.f);
  let cur = null, prev = null;
  for (const s of seq){
    if (s.id !== cur){
      if (cur != null){ brk++; if (s.f - prev <= 8) b8++; }
      cur = s.id;
    }
    prev = s.f;
  }
}
console.log('页面代码跑出：号 %d  串扰 %d 号 / %d 帧  人物级断点 %d（≤8 帧 %d）  未给号 %d/%d',
  R.nIds, imp, bad, brk, b8, unt, tot);
console.log('去重：杀 %d 框（其中躯干算不出 %d）；出生门挡住 %d 个候选；重连 %d 次',
  R.nDedup, R.nNoTorso, R.nBirthBlocked, R.nRelink);
console.log('目标值（实验台定稿）：号 30  串扰 2 号 / 24 帧  人物级断点 28（≤8 帧 4）  未给号 59');
