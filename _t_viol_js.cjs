// 只读：查 12.23 s 附近 #8 为什么亮红大点（viol）。
// 红大点 = trackRows 里 viol 为真，判据 step > 0.40*gap（米制），
// 而 step 用的是「原始」脚点，画面上看到的是同一份原始脚点（变体不做时域平滑）。
const fs = require('fs');
const M = require('./_t_track_extract.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const VAR = process.argv[2] || 'ylp640_320';
const T0 = +(process.argv[3] || 12.10);
const T1 = +(process.argv[4] || 12.40);
const rows = D.people[VAR];

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const ground = (ix, iy) => {
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  return [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
};
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = M.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const ix = ft[0], iy = ft[1];
  const q = ground(ix, iy);
  if (!q || !q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy,
          box: [b[0], b[1], b[2], b[3]]};
};

const r = M.trackRows(rows, measure);

// 全段 viol 统计
let nTot = 0, nViol = 0;
const violList = [];
for (const [t, cur] of r.tracks){
  for (const e of cur){
    nTot++;
    if (e[3]){ nViol++; violList.push([t, e[0]]); }
  }
}
console.log('%s：框 %d，viol %d 次（%.3f%%）', VAR, nTot, nViol, 100 * nViol / nTot);
console.log('前 40 s 的 viol：', JSON.stringify(violList.filter(v => v[0] < 40)));

// 时间窗内逐帧
const idxs = [];
r.tracks.forEach((row, i) => { if (row[0] >= T0 && row[0] <= T1) idxs.push(i); });
const cov = new Set();
for (const i of idxs) for (const e of r.tracks[i][1]) cov.add(e[0]);
console.log('\n窗口内出现的 ID：', [...cov].sort((a, b) => a - b).join(','));
console.log('%-9s %4s %9s %9s %7s %7s %6s %5s %6s',
  't', 'ID', 'x(640)', 'y(360)', 'step_m', '门限', 'gap', 'viol', 'm/px_y');
for (const i of idxs){
  const [t, cur] = r.tracks[i];
  const prev = new Map((r.tracks[i - 1] ? r.tracks[i - 1][1] : []).map(e => [e[0], e]));
  for (const e of cur){
    const p = prev.get(e[0]);
    const g = ground(e[1], e[2]);
    const gy = ground(e[1], e[2] + 1 / 360);      // 纵向 1 px（640 口径）对应多少米
    const mpx = (g && gy) ? Math.abs(gy[1] - g[1]) : NaN;
    const step = p ? Math.hypot(g[0] - ground(p[1], p[2])[0],
                                g[1] - ground(p[1], p[2])[1]) : NaN;
    const gap = p ? 1 : 0;
    const gate = 0.40 * Math.min(gap, 8) + 0.05;
    const mark = e[3] ? ' <<< 红大点' : '';
    console.log('%-9.4f %4d %9.2f %9.2f %7s %7s %6d %5s %6.3f%s',
      t, e[0], e[1] * 640, e[2] * 360,
      isFinite(step) ? step.toFixed(3) : '-', gap ? gate.toFixed(2) : '-',
      gap, e[3] ? 'YES' : '', mpx, mark);
  }
}

// #8 的完整生存期
const life = new Map();
for (const [t, cur] of r.tracks) for (const e of cur){
  const a = life.get(e[0]) || {n: 0, t0: t, t1: t, nv: 0};
  a.n++; a.t1 = t; if (e[3]) a.nv++;
  life.set(e[0], a);
}
console.log('\n#8 生存期：%s', JSON.stringify(life.get(8)));
console.log('总 ID 数：', life.size);
