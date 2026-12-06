// 只读：放宽门限的副作用 —— 每次「断后重连」都看两框在图像上是否还是同一个框。
// 判危险：IoU < 0.3 且框中心位移 > 10 px（640 口径）。代码与 index.html 同口径，只加记账。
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
const toCourt = (ix, iy) => {
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  return q0 ? [q0[0] * HI.SC[0], q0[1] * HI.SC[1]] : null;
};
const localScale = (ix, iy) => {
  const a = toCourt(ix, iy); if (!a) return 0.05;
  const bx = toCourt(ix + 1 / 640, iy), by = toCourt(ix, iy + 1 / 360);
  const sx = bx ? Math.hypot(bx[0] - a[0], bx[1] - a[1]) : 0;
  const sy = by ? Math.hypot(by[0] - a[0], by[1] - a[1]) : 0;
  return Math.max(sx, sy);
};
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = M.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q = toCourt(ft[0], ft[1]);
  if (!q || !q.every(v => isFinite(v))) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1],
          box: [b[0], b[1], b[2], b[3]], sc: localScale(ft[0], ft[1])};
};
const iou = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return ua > 1e-9 ? inter / ua : 0;
};
const cdist = (a, b) => Math.hypot((a[0] + a[2] - b[0] - b[2]) / 2 * 640, (a[1] + a[3] - b[1] - b[3]) / 2 * 360);

function run(mode, k){
  const MAX_GAP = 8, MAX_GAP_OCC = 30;
  const active = []; let nextId = 1;
  const re = [];   // 重连记录
  const gapLimitFor = (tr, infos) => {
    if (tr.box && infos) for (const it of infos)
      if (it.box && M.boxContRatio(tr.box, it.box) >= 0.20) return MAX_GAP_OCC;
    return MAX_GAP;
  };
  const gate = (it, gap) => mode === 'base' ? 0.40 * Math.min(gap, MAX_GAP) + 0.05
                          : mode === 'px' ? Math.max(0.40 * Math.min(gap, MAX_GAP) + 0.05, k * it.sc)
                          : k * Math.min(gap, MAX_GAP) + 0.05;
  for (let i = 0; i < rows.length; i++){
    const t = rows[i][0], boxes = rows[i][1] || [];
    const infos = [];
    for (const p of boxes){ const m = measure(p); if (m) infos.push(m); }
    for (const tr of active) M.kfPredict(tr.kf);
    const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));
    const used = new Array(infos.length).fill(false);
    if (activeNow.length && infos.length){
      const nT = activeNow.length, nD = infos.length, N = Math.max(nT, nD);
      const BIG = 1e6, UNMATCH = 1e5;
      const C = Array.from({length: N}, () => new Array(N).fill(0));
      const pinfo = Array.from({length: N}, () => new Array(N).fill(null));
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++){
        if (r < nT && c < nD){
          const tr = activeNow[r], it = infos[c], gap = i - tr.last;
          const step = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
          const sizeOk = 0.5 <= (it.w + 1) / (tr.w + 1) <= 2.0 && 0.5 <= (it.h + 1) / (tr.h + 1) <= 2.0;
          if (step > gate(it, gap) || !sizeOk) C[r][c] = BIG;
          else {
            const [y, S, d2] = M.kfInnovate(tr.kf, it.f);
            C[r][c] = Math.sqrt(d2) + 0.2 * step;
            pinfo[r][c] = {step, gap, y, S};
          }
        } else if (r < nT || c < nD) C[r][c] = UNMATCH; else C[r][c] = 0;
      }
      const asg = M.hungarian(C);
      for (let r = 0; r < nT; r++){
        const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;
        if (!pc) continue;
        const tr = activeNow[r], it = infos[c];
        used[c] = true;
        if (pc.gap > 1 && tr.box) re.push({t, id: tr.id, gap: pc.gap, iou: iou(tr.box, it.box), d: cdist(tr.box, it.box)});
        M.kfUpdate(tr.kf, pc.y, pc.S);
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
      }
    }
    for (let j = 0; j < infos.length; j++){
      if (used[j]) continue;
      const it = infos[j];
      active.push({id: nextId++, kf: M.kfNew(it.f[0], it.f[1]), z: it.f, w: it.w, h: it.h, last: i, box: it.box});
    }
    for (let k2 = active.length - 1; k2 >= 0; k2--)
      if (i - active[k2].last > gapLimitFor(active[k2], infos)) active.splice(k2, 1);
  }
  const bad = re.filter(r => r.iou < 0.3 && r.d > 10);
  return {re: re.length, bad: bad.length, maxId: nextId - 1};
}

for (const [m, k] of [['base', 0], ['px', 3], ['px', 5], ['px', 8], ['step', 0.55], ['step', 0.85]]){
  const r = run(m, k);
  console.log(`${m}${m === 'base' ? '' : ' k=' + k}: ID ${r.maxId}  断后重连 ${r.re} 次  ` +
    `危险重连(IoU<0.3且位移>10px) ${r.bad} 次 (${(100 * r.bad / Math.max(1, r.re)).toFixed(1)}%)`);
}
