// 只读：跑整段，列出每个 ID 的生存区间，并打印指定时间窗内每帧的输出号。
const fs = require('fs');
const M = require('./_t_track_extract.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const VAR = process.argv[2] || 'ylp640_320';
const rows = D.people[VAR];
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = M.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const ix = ft[0], iy = ft[1];
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy, box: [b[0], b[1], b[2], b[3]]};
};
const r = M.trackRows(rows, measure);
const life = new Map();
for (const [t, cur] of r.tracks) for (const row of cur){
  const e = life.get(row[0]) || {n: 0, t0: t, t1: t};
  e.n++; e.t1 = t; life.set(row[0], e);
}
console.log(`ID 总数 ${life.size}`);
for (const [id, e] of [...life].sort((a, b) => a[0] - b[0])){
  if (e.n < 15) continue;
  console.log(`  #${id}: ${e.n} 帧  ${e.t0.toFixed(2)} → ${e.t1.toFixed(2)} s`);
}
console.log('\n--- 11.5~12.2 每帧输出 ---');
for (const [t, cur] of r.tracks){
  if (t < 11.5 || t > 12.2) continue;
  console.log(`${t.toFixed(3)}: ` + cur.map(x => '#' + x[0]).join(' '));
}
