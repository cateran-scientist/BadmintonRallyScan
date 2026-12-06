// 用真实 pose 数据跑 index.html 里原样的 trackRows，核对与 Python 复刻一致。
// 目的：确认「遮挡判据换成图像包含度」这一处改动的实际效果（ID 数、#4 是否接回）。
const fs = require('fs');
const {trackRows} = require('./_t_track_extract.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people.ylp640;

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};

// 与 index.html 的 ensureVariantTracks / poseTorsoX 同口径
function torsoX(p) {
  const b = p.bbox, kp = p.kpts;
  let x = (b[0] + b[2]) / 2;
  if (kp) {
    const xs = [];
    for (const i of [5, 6, 11, 12]) {
      const q = kp[i];
      if (q && q[2] > 0.2) xs.push(q[0]);
    }
    if (xs.length >= 2) x = xs.reduce((a, c) => a + c, 0) / xs.length;
  }
  return x;
}

const measure = p => {
  const b = p.bbox;
  if (!b || b.length < 4) return null;
  const ix = torsoX(p), iy = b[3];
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

const life = new Map(), seq = new Map();
for (const [t, cur] of tracks) {
  for (const row of cur) {
    const id = row[0];
    life.set(id, (life.get(id) || 0) + 1);
    if (!seq.has(id)) seq.set(id, []);
    seq.get(id).push([t, row[1], row[2]]);   // 归一化 ix, iy
  }
}
const lens = [...life.values()].sort((a, b) => b - a);
const short = lens.filter(v => v <= 5).length;
console.log(`ID 总数 ${life.size}  ≤5帧 ${short}  最长 5 条 [${lens.slice(0, 5)}]`);

// #4 那一例：1.667 s 在 (1.11,8.98) 米制 → 换回归一化不必要，直接看同一 ID 是否贯穿
// 用地面位置找：1.667 s 场上有谁离 (1.11,8.98) 最近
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
const g = nearest(1.667, [1.11, 8.98]);
const b = nearest(2.333, [1.15, 8.89]);
console.log(`断轨案例：1.667 s #${g ? g[1] : '-'} → 2.333 s #${b ? b[1] : '-'}  ` +
            (g && b && g[1] === b[1] ? '接回' : '换号'));
