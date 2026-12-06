// 离线实验：trackRows 的可调参副本（用于扫描帧间硬门/图像二次判定），逻辑与 index.html 一致
const {kfNew, kfPredict, kfInnovate, kfUpdate, hungarian, boxContRatio, footPtOf} = require('./_t_track_extract.js');

const P = {
  MAX_STEP: 0.40,      // 物理步长上限（m/帧）
  GATE_EXTRA: 0.05,    // 门限余量（m）
  GATE_GAP1: 0,        // >0 时，断 1 帧的门限至少给到这么大（m）
  IMG_RESCUE_PX: 0,    // >0 时：地面步长超门但图像脚点位移 <= 该值（640×360 px）则放行
  NOISE_PX: 0,         // >0 时：门限不低于「这么多像素」在该处折算成的地面距离（按单应局部尺度）
  PRED_HYBRID: 0,      // 1 = 步长取 min(到上次观测, 到卡尔曼预测)，任一条过门即放行
  GATE_EMA: 0,         // >0 时门限基准改用 EMA 平滑位置（只影响门限，不改落盘）
  MAX_GAP: 8,
  MAX_GAP_OCC: 30,
};

function trackRowsP(rows, measureOf, opt) {
  const O = Object.assign({}, P, opt || {});
  const {MAX_STEP, GATE_EXTRA, GATE_GAP1, IMG_RESCUE_PX, MAX_GAP, MAX_GAP_OCC,
         PRED_HYBRID, GATE_EMA, NOISE_PX} = O;
  const OCC_CONT = 0.20;
  const active = [];
  let nextId = 1;
  const out = [], foot = [], events = [];
  const gapLimitFor = (tr, infos) => {
    const lb = tr.box;
    if (lb && infos) for (const it of infos) if (it.box && boxContRatio(lb, it.box) >= OCC_CONT) return MAX_GAP_OCC;
    return MAX_GAP;
  };
  for (let i = 0; i < rows.length; i++) {
    const t = rows[i][0], boxes = rows[i][1] || [];
    const infos = [];
    for (const p of boxes) {
      const m = measureOf(p);
      if (!m) continue;
      infos.push({p, f: m.f, w: m.w, h: m.h, ix: m.ix, iy: m.iy, scale: m.scale, box: m.box});
    }
    for (const tr of active) kfPredict(tr.kf);
    const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));
    const used = new Array(infos.length).fill(false);
    const cur = [];
    let maxStep = 0, nViol = 0;
    if (activeNow.length && infos.length) {
      const nT = activeNow.length, nD = infos.length, N = Math.max(nT, nD);
      const BIG = 1e6, UNMATCH = 1e5;
      const C = Array.from({length: N}, () => new Array(N).fill(0));
      const pinfo = Array.from({length: N}, () => new Array(N).fill(null));
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        if (r < nT && c < nD) {
          const tr = activeNow[r], it = infos[c];
          const gap = i - tr.last;
          const gl = Math.min(gap, MAX_GAP);
          let gate = MAX_STEP * gl + GATE_EXTRA;
          if (gap === 1 && GATE_GAP1 > 0) gate = Math.max(gate, GATE_GAP1);
          if (NOISE_PX > 0 && it.scale) gate = Math.max(gate, NOISE_PX * it.scale);
          const stepZ = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
          const bz = (GATE_EMA > 0 && tr.sz) ? tr.sz : tr.z;
          let step = Math.hypot(it.f[0] - bz[0], it.f[1] - bz[1]);
          if (PRED_HYBRID && gap <= 2) {
            const stepP = Math.hypot(it.f[0] - tr.kf.p[0], it.f[1] - tr.kf.p[1]);
            if (stepP < step) step = stepP;
          }
          const sizeOk = 0.5 <= (it.w + 1) / (tr.w + 1) <= 2.0 && 0.5 <= (it.h + 1) / (tr.h + 1) <= 2.0;
          let ok = step <= gate && sizeOk;
          let rescued = false;
          if (!ok && IMG_RESCUE_PX > 0 && sizeOk && step <= MAX_STEP * gl + 1.5) {
            const dpx = Math.hypot((it.ix - tr.ix) * 640, (it.iy - tr.iy) * 360);
            if (dpx <= IMG_RESCUE_PX) { ok = true; rescued = true; }
          }
          if (!ok) C[r][c] = BIG;
          else {
            const [y, S, d2] = kfInnovate(tr.kf, it.f);
            C[r][c] = Math.sqrt(d2) + 0.2 * stepZ;
            pinfo[r][c] = {step, stepZ, gap, y, S, rescued, gate};
          }
        } else if (r < nT || c < nD) C[r][c] = UNMATCH;
        else C[r][c] = 0;
      }
      const asg = hungarian(C);
      for (let r = 0; r < nT; r++) {
        const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;
        if (!pc) continue;
        const tr = activeNow[r], it = infos[c];
        used[c] = true;
        kfUpdate(tr.kf, pc.y, pc.S);
        const oldBox = tr.box, oldIx = tr.ix, oldIy = tr.iy;
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
        tr.ix = it.ix; tr.iy = it.iy;
        tr.sz = tr.sz ? [GATE_EMA * it.f[0] + (1 - GATE_EMA) * tr.sz[0],
                         GATE_EMA * it.f[1] + (1 - GATE_EMA) * tr.sz[1]] : it.f;
        if (pc.gap === 1 && pc.stepZ > MAX_STEP + GATE_EXTRA) {
          const a = oldBox, b = it.box;
          const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
          const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
          const inter = w > 0 && h > 0 ? w * h : 0;
          const uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
          const dpx = Math.hypot((it.ix - oldIx) * 640, (it.iy - oldIy) * 360);
          events.push({i, kind: 'wide1', id: tr.id, step: pc.stepZ, iou: uni > 0 ? inter / uni : 0, dpx, gy: it.f[1], sc: it.scale});
        }
        if (pc.rescued) events.push({i, kind: 'rescue', id: tr.id, step: pc.step, gate: pc.gate});
        const viol = pc.step > MAX_STEP * pc.gap + 1e-9;
        if (viol) nViol++;
        maxStep = Math.max(maxStep, pc.step / pc.gap);
        cur.push([tr.id, it.ix, it.iy, viol, it.p]);
      }
    }
    for (let j = 0; j < infos.length; j++) {
      if (used[j]) continue;
      const it = infos[j];
      // 诊断：这个检测为什么没人认领——最近的活跃轨迹差多少
      let near = null;
      for (const tr of active) {
        const d = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
        const inNow = activeNow.indexOf(tr) >= 0;
        if (!near || d < near.d) near = {id: tr.id, d, gap: i - tr.last, inNow};
      }
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f, w: it.w, h: it.h,
                  last: i, box: it.box, ix: it.ix, iy: it.iy};
      active.push(tr);
      events.push({i, kind: 'born', id: tr.id, near});
      cur.push([tr.id, it.ix, it.iy, false, it.p]);
    }
    for (let k = active.length - 1; k >= 0; k--) if (i - active[k].last > gapLimitFor(active[k], infos)) active.splice(k, 1);
    out.push([t, cur]); foot.push([t, maxStep, nViol]);
  }
  return {tracks: out, foot, events};
}
module.exports = {trackRowsP, P};
