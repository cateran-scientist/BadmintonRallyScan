// 用真实 pose 数据跑 index.html 里原样的 trackRows + footPtOf，核对与 Python 端同口径实现一致。
const fs = require('fs');
const {trackRows, footPtOf} = require('./_t_track_extract.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people.ylp640;

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};

const measure = p => {
  const b = p.bbox;
  if (!b || b.length < 4) return null;
  const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const ix = ft[0], iy = ft[1];
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);   // 归一化 → 640×360 像素
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]]; // 像素 → 球场米制
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy,
          box: [b[0], b[1], b[2], b[3]]};
};

const t0 = Date.now();
const r = trackRows(rows, measure);
const tracks = r.tracks;
console.log(`跑了 ${tracks.length} 帧，耗时 ${Date.now() - t0} ms`);

const life = new Map();
for (const [, cur] of tracks) for (const row of cur) life.set(row[0], (life.get(row[0]) || 0) + 1);
const lens = [...life.values()].sort((a, b) => b - a);
console.log(`ID 总数 ${life.size}  ≤5帧 ${lens.filter(v => v <= 5).length}  最长 5 条 [${lens.slice(0, 5)}]`);

function nearest(t, xy) {
  let best = null;
  for (const [tt, cur] of tracks) {
    if (Math.abs(tt - t) > 1e-6) continue;
    for (const row of cur) {
      const g = measure(row[4]);
      if (!g) continue;
      const d = Math.hypot(g.f[0] - xy[0], g.f[1] - xy[1]);
      if (d < 0.6 && (!best || d < best[0])) best = [d, row[0]];
    }
  }
  return best;
}
const g1 = nearest(1.667, [1.11, 8.98]);
const g2 = nearest(2.333, [1.15, 8.89]);
console.log(`断轨案例：1.667 s #${g1 ? g1[1] : '-'} → 2.333 s #${g2 ? g2[1] : '-'}  ` +
            (g1 && g2 && g1[1] === g2[1] ? '接回' : '换号'));

// ---- 脚点逐框比对：把 JS 的 footPtOf 结果落盘，Python 那边同一份数据再算一遍 ----
const out = [];
rows.forEach((row, i) => {
  const boxes = row[1] || [];
  boxes.forEach((p, j) => {
    const ft = footPtOf(p) || [(p.bbox[0] + p.bbox[2]) / 2, p.bbox[3]];
    out.push([i, j, +ft[0].toFixed(6), +ft[1].toFixed(6)]);
  });
});
fs.writeFileSync('_t_js_foot.json', JSON.stringify(out));
console.log(`脚点落盘 ${out.length} 个框 → _t_js_foot.json`);
