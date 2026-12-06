/* 用生产真正的输入（sig/ground_*.json 的 people 扁平行）跑前端同一份 trackRows。
   只为核对「用户在页面上看到的 #4→#5 到底是哪份数据产生的」，不改任何文件。 */
const fs = require('fs');
const { trackRows, footPtOf } = require('./_t_track_extract.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const G = JSON.parse(fs.readFileSync('sig/ground_f1cccc0ae621e979.json', 'utf8'));

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const measure = p => {
  if (!p || p.length < 5) return null;
  const ft = footPtOf(p) || [(p[0] + p[2]) / 2, p[3]];
  const q0 = applyH(HI.Hg, ft[0] * 640, ft[1] * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return { f: q, w: (p[2] - p[0]) * 640, h: (p[3] - p[1]) * 360, ix: ft[0], iy: ft[1],
           box: [p[0], p[1], p[2], p[3]] };
};

console.log('文件 path =', G.path, ' t0=', G.t0, ' t1=', G.t1, ' 帧数', G.people.length);
const r = trackRows(G.people, measure);

const life = new Map();
r.tracks.forEach(tr => { for (const c of tr[1]) life.set(c[0], (life.get(c[0]) || 0) + 1); });
const lens = [...life.values()].sort((a, b) => b - a);
console.log(`ID 总数 ${life.size}  ≤5帧 ${lens.filter(v => v <= 5).length}  最长 ${lens[0]}`);

const at = t => {
  const i = Math.round(t * 30);
  const row = r.tracks[i];
  return row ? row[1].map(c => c[0]) : [];
};
const idNear = (t, fx, fy) => {
  const i = Math.round(t * 30);
  const row = r.tracks[i]; if (!row) return null;
  let best = null, bd = 1e9;
  for (const c of row[1]) {
    const d = Math.hypot((c[1] - fx) * 640, (c[2] - fy) * 360);
    if (d < bd) { bd = d; best = c[0]; }
  }
  return best;
};
for (const t of [0.533, 0.567, 0.600, 0.633, 0.667, 0.700, 0.733, 0.767, 0.800]) {
  console.log(`t=${t.toFixed(3)} 全部号=[${at(t).join(',')}]  脚点(400,248)最近的号=#${idNear(t, 400, 248)}`);
}
