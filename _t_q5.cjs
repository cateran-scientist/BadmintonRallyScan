const fs = require('fs');
const X = require('./_t_track_extract.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people['ylp640_256'];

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
const measure = p => {
  const b = p && p.bbox;
  if (!b) return null;
  const tor = X.poseTorso(p);
  const fp = X.poseFootOf(p, tor);
  const q = toCourt(fp.ix, fp.iy);
  if (!q) return null;
  const qy = toCourt(fp.ix, Math.min(1, fp.iy + 1 / 360));
  const mpp = qy ? Math.hypot(q[0] - qy[0], q[1] - qy[1]) : 0;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: fp.ix, iy: fp.iy, mpp: mpp,
          box: [b[0], b[1], b[2], b[3]]};
};

const want = [0.742, 0.586, 0.784, 0.767];
let best = 1e9, pick = null;
for (const p of rows[1727][1]){
  const d = Math.abs(p.bbox[0] - want[0]) + Math.abs(p.bbox[1] - want[1]) +
            Math.abs(p.bbox[2] - want[2]) + Math.abs(p.bbox[3] - want[3]);
  if (d < best){ best = d; pick = p; }
}
console.log('匹配误差', best.toFixed(4));
const last = measure(pick);
console.log('号5 最后一帧（1727）测量：地面 %.2f,%.2f 框高 %.0fpx mpp %.3f', last.f[0], last.f[1], last.h, last.mpp);

for (let f = 1728; f <= 1741; f++) {
  const dd = X.dedupPoseFrame(rows[f][1]);
  const infos = dd.keep.map(measure).filter(Boolean);
  let cont = 0;
  for (const it of infos) cont = Math.max(cont, X.boxContRatio(last.box, it.box));
  const gap = f - 1727;
  const lim = cont >= 0.20 ? 30 : 8;
  let extra = '';
  if (f === 1739) {
    let it = infos[0], best = 1e9;
    for (const q of infos){ const d = Math.hypot(q.f[0] - last.f[0], q.f[1] - last.f[1]); if (d < best){ best = d; it = q; } }
    const step = Math.hypot(it.f[0] - last.f[0], it.f[1] - last.f[1]);
    const gate = 0.40 * Math.min(gap, 3) + 0.05 + 1.4 * it.mpp;
    const sz = (it.h + 1) / (last.h + 1);
    extra = '  ⇒ 若还活着：步长 %.2f m / 门限 %.2f m，高度比 %.2f' ;
    extra = require('util').format(extra, step, gate, sz);
  }
  console.log('帧%d gap %2d 最大包含度 %.2f ⇒ 上限 %2d %s %s',
              f, gap, cont, lim, (gap > lim ? '★ 已退役' : '仍存活'), extra);
}
