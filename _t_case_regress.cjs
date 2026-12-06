// 已知案例回归：0:00.57 / 0:01.67-0:02.33 / 0:08.27
const fs = require('fs');
const {footPtOf, trackRows} = require('./_t_track_extract.js');
const {trackRowsP} = require('./_t_track_exp.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people.ylp640;
const applyH = (H, x, y) => { const d = H[2][0] * x + H[2][1] * y + H[2][2]; if (!d) return null; return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d]; };
const measure = p => {
  const b = p.bbox; if (!b || b.length < 4) return null;
  const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q0 = applyH(HI.Hg, ft[0] * 640, ft[1] * 360); if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  const qx = applyH(HI.Hg, ft[0] * 640 + 1, ft[1] * 360), qy = applyH(HI.Hg, ft[0] * 640, ft[1] * 360 + 1);
  let scale = 0;
  if (qx && qy) scale = Math.max(Math.hypot((qx[0] - q0[0]) * HI.SC[0], (qx[1] - q0[1]) * HI.SC[1]),
                                 Math.hypot((qy[0] - q0[0]) * HI.SC[0], (qy[1] - q0[1]) * HI.SC[1]));
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], scale, box: [b[0], b[1], b[2], b[3]]};
};
const idAt = (res, t) => {
  for (const [tt, cur] of res.tracks) if (Math.abs(tt - t) < 1e-6) return cur.map(c => c[0]);
  return [];
};
const idNear = (res, t, xy) => {
  let best = null;
  for (const [tt, cur] of res.tracks) {
    if (Math.abs(tt - t) > 1e-6) continue;
    for (const c of cur) {
      const m = measure(c[4]); if (!m) continue;
      const d = Math.hypot(m.f[0] - xy[0], m.f[1] - xy[1]);
      if (!best || d < best.d) best = {d, id: c[0]};
    }
  }
  return best ? best.id : null;
};
const cases = [
  ['0:00.57→0:00.73', 0.567, [2.26, 8.63], 0.733, [1.96, 9.01]],
  ['0:01.67→0:02.33', 1.667, [1.11, 8.98], 2.333, [1.15, 8.89]],
  ['0:08.23→0:08.27', 8.233, [3.81, 11.17], 8.267, [4.01, 10.46]],
];
for (const [name, opt] of [['原样', {}], ['断1帧0.85', {GATE_GAP1: 0.85}], ['噪声地板5px', {NOISE_PX: 5}], ['图像救援6px', {IMG_RESCUE_PX: 6}]]) {
  const r = trackRowsP(rows, measure, opt);
  const life = new Map(); r.tracks.forEach(tr => { for (const c of tr[1]) life.set(c[0], (life.get(c[0]) || 0) + 1); });
  const lens = [...life.values()].sort((a, b) => b - a);
  console.log(`\n[${name}] ID ${life.size} ≤5帧 ${lens.filter(v => v <= 5).length} 最长 ${lens[0]}`);
  for (const [nm, t1, p1, t2, p2] of cases) {
    const a = idNear(r, t1, p1), b = idNear(r, t2, p2);
    console.log(`   ${nm}  #${a} → #${b}  ${a === b ? '接回' : '换号'}`);
  }
}
