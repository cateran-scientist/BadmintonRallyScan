// 自动生成：从 index.html 原样抽取（_t_extract_js.py），不要手改
const FOOT_K = 0.46;
const OCC_CONT = 0.20;

const KF_F = [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]];
const KF_FT = [[1, 0, 0], [1, 1, 0], [0.5, 1, 1]];
const KF_Q = (() => {
  const q = 1e-7;
  return [[q / 20, q / 8, q / 6], [q / 8, q / 3, q / 2], [q / 6, q / 2, q]];
})();
const KF_R = 0.12 * 0.12;
const KF_VMAX = 12 / 30, KF_AMAX = 5.5 / (30 * 30);
function mat3mul(A, B){
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++){
    let s = 0;
    for (let k = 0; k < 3; k++) s += A[i][k] * B[k][j];
    C[i][j] = s;
  }
  return C;
}

function footPtOf(p){
  let b = null, kp = null;
  if (Array.isArray(p)){
    b = p;
    if (p.length >= 5 + 51){
      kp = [];
      for (let i = 0; i < 17; i++) kp.push([p[5 + i * 3], p[5 + i * 3 + 1], p[5 + i * 3 + 2]]);
    }
  } else if (p){
    b = p.bbox || null; kp = p.kpts || null;
  }
  if (!b || b.length < 4) return null;
  let tx = (b[0] + b[2]) / 2;
  if (kp){
    let sum = 0, n = 0;
    for (const i of [5, 6, 11, 12]){
      const q = kp[i];
      if (q && q[2] >= 0.2){ sum += q[0]; n++; }
    }
    if (n >= 2) tx = sum / n;
  }
  /* v3 口径（《人形检测任务书》§27，用户 2026-12-06 20:14 口述）：
     a = 两脚踝高度差的一半；M = 躯干中心到框底的垂足；
     脚点 = M 上方距离 a 的点 = (躯干 x, 框底 y − a)。
     退化（没找到脚踝 / 两踝重合）→ 脚点即 M。膝不参与。 */
  let a = 0;
  if (kp){
    const al = kp[15], ar = kp[16];
    if (al && ar && al[2] >= 0.2 && ar[2] >= 0.2) a = Math.abs(al[1] - ar[1]) / 2;
  }
  const ty = b[3] - a;
  return [tx, ty];
}

function footOfOrBottom(p){
  const q = footPtOf(p);
  if (q) return q;
  return [(p[0] + p[2]) / 2, p[3]];
}

function kfClampAxis(kf, ax){
  if (kf.v[ax] > KF_VMAX) kf.v[ax] = KF_VMAX;
  else if (kf.v[ax] < -KF_VMAX) kf.v[ax] = -KF_VMAX;
  if (kf.a[ax] > KF_AMAX) kf.a[ax] = KF_AMAX;
  else if (kf.a[ax] < -KF_AMAX) kf.a[ax] = -KF_AMAX;
}

function kfNew(x, y){
  const P = () => [[0.01, 0, 0], [0, 0.04, 0], [0, 0, 0.0001]];
  return {p: [x, y], v: [0, 0], a: [0, 0], P: [P(), P()]};
}

function kfPredict(kf){
  for (let ax = 0; ax < 2; ax++){
    kf.p[ax] += kf.v[ax] + 0.5 * kf.a[ax];
    kf.v[ax] += kf.a[ax];
    const P = mat3mul(mat3mul(KF_F, kf.P[ax]), KF_FT);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) P[i][j] += KF_Q[i][j];
    kf.P[ax] = P;
    kfClampAxis(kf, ax);
  }
}

function kfInnovate(kf, z){
  const y = [z[0] - kf.p[0], z[1] - kf.p[1]];
  const S = [kf.P[0][0][0] + KF_R, kf.P[1][0][0] + KF_R];
  const d2 = y[0] * y[0] / Math.max(1e-9, S[0]) +
             y[1] * y[1] / Math.max(1e-9, S[1]);
  return [y, S, d2];
}

function kfUpdate(kf, y, S){
  for (let ax = 0; ax < 2; ax++){
    const P = kf.P[ax];
    const K = [P[0][0] / S[ax], P[1][0] / S[ax], P[2][0] / S[ax]];
    kf.p[ax] += K[0] * y[ax];
    kf.v[ax] += K[1] * y[ax];
    kf.a[ax] += K[2] * y[ax];
    const row0 = P[0].slice();
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) P[i][j] -= K[i] * row0[j];
    kfClampAxis(kf, ax);
  }
}

function hungarian(cost){
  /* 方阵最小代价分配；返回 assign[row] = col。用于匈牙利匹配。 */
  const n = cost.length;
  const u = new Array(n + 1).fill(0), v = new Array(n + 1).fill(0);
  const p = new Array(n + 1).fill(0), way = new Array(n + 1).fill(0);
  for (let i = 1; i <= n; i++){
    p[0] = i;
    let j0 = 0;
    const minv = new Array(n + 1).fill(Infinity);
    const used = new Array(n + 1).fill(false);
    do{
      used[j0] = true;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= n; j++){
        if (used[j]) continue;
        const cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (cur < minv[j]){ minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta){ delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= n; j++){
        if (used[j]){ u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do{ const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const ans = new Array(n).fill(-1);
  for (let j = 1; j <= n; j++) if (p[j] > 0) ans[p[j] - 1] = j - 1;
  return ans;
}

function boxContRatio(a, b){
  if (!a || !b) return 0;
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const ar = (a[2] - a[0]) * (a[3] - a[1]);
  return ar > 1e-9 ? (w * h) / ar : 0;
}

function trackRows(rows, measureOf){
  const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;
  const active = [];
  let nextId = 1;
  const out = [], foot = [];
  const gapLimitFor = (tr, infos) => {
    /* 我最后被看到时占的那块图像，现在被别人占了多少？
       被吃掉 >= OCC_CONT → 视为被遮挡，上限放宽到 30 帧。
       没有 box 的旧数据退化成普通上限。 */
    const lb = tr.box;
    if (lb && infos){
      for (const it of infos){
        if (it.box && boxContRatio(lb, it.box) >= OCC_CONT) return MAX_GAP_OCC;
      }
    }
    return MAX_GAP;
  };
  for (let i = 0; i < rows.length; i++){
    const t = rows[i][0], boxes = rows[i][1] || [];
    const infos = [];
    for (const p of boxes){
      const m = measureOf(p);
      if (!m) continue;
      infos.push({p, f: m.f, w: m.w, h: m.h, ix: m.ix, iy: m.iy, box: m.box});
    }
    for (const tr of active) kfPredict(tr.kf);
    const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));
    const used = new Array(infos.length).fill(false);
    const cur = [];
    let maxStep = 0, nViol = 0;
    if (activeNow.length && infos.length){
      const nT = activeNow.length, nD = infos.length, N = Math.max(nT, nD);
      const BIG = 1e6, UNMATCH = 1e5;
      const C = Array.from({length: N}, () => new Array(N).fill(0));
      const pinfo = Array.from({length: N}, () => new Array(N).fill(null));
      for (let r = 0; r < N; r++){
        for (let c = 0; c < N; c++){
          if (r < nT && c < nD){
            const tr = activeNow[r], it = infos[c];
            const gap = i - tr.last;
            const gl = Math.min(gap, MAX_GAP);
            const step = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
            const sizeOk = 0.5 <= (it.w + 1) / (tr.w + 1) <= 2.0 &&
                           0.5 <= (it.h + 1) / (tr.h + 1) <= 2.0;
            if (step > MAX_STEP * gl + 0.05 || !sizeOk){
              C[r][c] = BIG;
            } else {
              const [y, S, d2] = kfInnovate(tr.kf, it.f);
              C[r][c] = Math.sqrt(d2) + 0.2 * step;
              pinfo[r][c] = {step, gap, y, S};
            }
          } else if (r < nT || c < nD){
            C[r][c] = UNMATCH;
          } else {
            C[r][c] = 0;
          }
        }
      }
      const asg = hungarian(C);
      for (let r = 0; r < nT; r++){
        const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;
        if (!pc) continue;
        const tr = activeNow[r], it = infos[c];
        used[c] = true;
        kfUpdate(tr.kf, pc.y, pc.S);
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
        const viol = pc.step > MAX_STEP * pc.gap + 1e-9;
        if (viol) nViol++;
        maxStep = Math.max(maxStep, pc.step / pc.gap);
        cur.push([tr.id, it.ix, it.iy, viol, it.p]);
      }
    }
    for (let j = 0; j < infos.length; j++){
      if (used[j]) continue;
      const it = infos[j];
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,
                  w: it.w, h: it.h, last: i, box: it.box};
      active.push(tr);
      cur.push([tr.id, it.ix, it.iy, false, it.p]);
    }
    for (let k = active.length - 1; k >= 0; k--){
      if (i - active[k].last > gapLimitFor(active[k], infos)) active.splice(k, 1);
    }
    out.push([t, cur]); foot.push([t, maxStep, nViol]);
  }
  return {tracks: out, foot};
}

module.exports = {footPtOf, footOfOrBottom, kfClampAxis, kfNew, kfPredict, kfInnovate, kfUpdate, hungarian, boxContRatio, trackRows};
