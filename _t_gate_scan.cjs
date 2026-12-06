// 只读：门限规则对比（v3 脚点，ylp640_320）。不改生产，只报 ID 数与 11.80s 这一例。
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
  if (!q0) return null;
  return [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
};
// 局部地面尺度：脚点处 1 px（640 口径）对应多少米（取 x/y 两个方向的较大者）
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

/* 复刻 trackRows，门限策略可换 */
function run(mode, kPx){
  const MAX_GAP = 8, MAX_GAP_OCC = 30;
  const active = []; let nextId = 1;
  const out = [];
  const gapLimitFor = (tr, infos) => {
    const lb = tr.box;
    if (lb && infos) for (const it of infos)
      if (it.box && M.boxContRatio(lb, it.box) >= 0.20) return MAX_GAP_OCC;
    return MAX_GAP;
  };
  const gate = (it, tr, gap) => {
    const gl = Math.min(gap, MAX_GAP);
    if (mode === 'base') return 0.40 * gl + 0.05;
    if (mode === 'px') return Math.max(0.40 * gl + 0.05, kPx * it.sc);
    if (mode === 'step') return kPx * gl + 0.05;
    return 0.40 * gl + 0.05;
  };
  for (let i = 0; i < rows.length; i++){
    const t = rows[i][0], boxes = rows[i][1] || [];
    const infos = [];
    for (const p of boxes){ const m = measure(p); if (m) infos.push(m); }
    for (const tr of active) M.kfPredict(tr.kf);
    const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));
    const used = new Array(infos.length).fill(false);
    const cur = [];
    if (activeNow.length && infos.length){
      const nT = activeNow.length, nD = infos.length, N = Math.max(nT, nD);
      const BIG = 1e6, UNMATCH = 1e5;
      const C = Array.from({length: N}, () => new Array(N).fill(0));
      const pinfo = Array.from({length: N}, () => new Array(N).fill(null));
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++){
        if (r < nT && c < nD){
          const tr = activeNow[r], it = infos[c];
          const gap = i - tr.last;
          const step = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
          const sizeOk = 0.5 <= (it.w + 1) / (tr.w + 1) <= 2.0 &&
                         0.5 <= (it.h + 1) / (tr.h + 1) <= 2.0;
          if (step > gate(it, tr, gap) || !sizeOk) C[r][c] = BIG;
          else {
            const [y, S, d2] = M.kfInnovate(tr.kf, it.f);
            C[r][c] = Math.sqrt(d2) + 0.2 * step;
            pinfo[r][c] = {step, gap, y, S};
          }
        } else if (r < nT || c < nD) C[r][c] = UNMATCH;
        else C[r][c] = 0;
      }
      const asg = M.hungarian(C);
      for (let r = 0; r < nT; r++){
        const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;
        if (!pc) continue;
        const tr = activeNow[r], it = infos[c];
        used[c] = true;
        M.kfUpdate(tr.kf, pc.y, pc.S);
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
        cur.push([tr.id, it.ix, it.iy, false, it.p, it.sc]);
      }
    }
    for (let j = 0; j < infos.length; j++){
      if (used[j]) continue;
      const it = infos[j];
      const tr = {id: nextId++, kf: M.kfNew(it.f[0], it.f[1]), z: it.f, w: it.w, h: it.h, last: i, box: it.box};
      active.push(tr); cur.push([tr.id, it.ix, it.iy, false, it.p, it.sc]);
    }
    for (let k = active.length - 1; k >= 0; k--)
      if (i - active[k].last > gapLimitFor(active[k], infos)) active.splice(k, 1);
    out.push([t, cur]);
  }
  // 这一例：11.767 认领 D3 的号 vs 11.800 认领 D3 的号
  const at = (tt) => {
    for (const [t, cur] of out) if (Math.abs(t - tt) < 1e-6)
      return cur.filter(x => Math.abs(x[2] * 360 - 233) < 3 || Math.abs(x[2] * 360 - 235) < 3).map(x => x[0]);
    return [];
  };
  const life = new Map();
  for (const [, cur] of out) for (const row of cur) life.set(row[0], (life.get(row[0]) || 0) + 1);
  const lens = [...life.values()].sort((a, b) => b - a);
  return {n: life.size, short: lens.filter(v => v <= 5).length, longest: lens[0],
          a: at(11.767), b: at(11.800)};
}

const cases = [['base', 0], ['px', 3], ['px', 5], ['px', 8], ['step', 0.55], ['step', 0.85]];
for (const [m, k] of cases){
  const r = run(m, k);
  console.log(`${m}${m === 'base' ? '' : ' k=' + k}: ID ${r.n}  ≤5帧 ${r.short}  最长 ${r.longest}  ` +
    `11.767号[${r.a}] → 11.800号[${r.b}] ${r.a.length && r.b.length && r.a[0] === r.b[0] ? '★接回' : '换号'}`);
}
