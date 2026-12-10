// 自动生成：从 index.html 原样抽取（_t_extract_js2.py），不要手改
const COURT_W = 6.10, COURT_L = 13.40;
const FOOT_K = 0.46;   // v2 口径的踝→脚底外推系数；v3 起不再参与计算，留作旧实验脚本引用
const OCC_CONT = 0.20;
const RELINK_JUMP_MAX = 1.20;
const RELINK_VMAX = 8.0;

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

function courtEdgeDist(f){
  /* 到球场矩形边界的距离（米）；在线外返回 0。 */
  const dx = Math.min(f[0], COURT_W - f[0]), dy = Math.min(f[1], COURT_L - f[1]);
  return (dx < 0 || dy < 0) ? 0 : Math.min(dx, dy);
}

function trackRows(rows, measureOf, relink){
  const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;
  /* ★ 2026-12-07 用户要求：追踪号严禁复用（一次运行里只能单调增）。
     原来距离门限按 min(gap, MAX_GAP=8) 放大，被遮挡时 gap 还能放宽到 30 帧
     ⇒ 允许 3.25 m 的「瞬移」，#23 就是这样从远端粉色人被接到网前另一个人身上。
     现在：遮挡只放宽**时间**，不放宽**距离** —— 距离一律按 min(gap, GAP_DIST_CAP) 算。 */
  const GAP_DIST_CAP = 3;                 /* 0.40×3+0.05 = 1.25 m，超过就不认是同一个人 */
  /* ★ 新轨迹的出生分数门：0 = 关闭（现行）。理由与实测见下面的新轨分支。 */
  const BIRTH_MIN_SCORE = 0;
  const active = [];
  const retired = new Set();              /* 已退役的追踪号：永不再分配、也不许复活 */
  let nextId = 1;
  const out = [], foot = [];
  let nRelink = 0;
  /* 帧率从数据里读（相邻两行的时间差），不写死 30。 */
  let fps = 30;
  for (let i = 1; i < rows.length && i < 200; i++){
    const dt = rows[i][0] - rows[i - 1][0];
    if (dt > 1e-4 && dt < 0.5){ fps = 1 / dt; break; }
  }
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
    globalThis.TR[i] = {i, nDet: infos.length,
      alive: active.map(t => ({id: t.id, last: t.last, gap: i - t.last, limit: gapLimitFor(t, infos), sc: t.sc})),
      matched: [], un: [], deleted: []};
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
            const gl = Math.min(gap, GAP_DIST_CAP);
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
    {
      const T_ = globalThis.TR[i];
      for (let r = 0; r < nT; r++){
        const c = asg[r];
        const pc = (c >= 0 && c < nD) ? pinfo[r][c] : null;
        if (pc){
          T_.matched.push({id: activeNow[r].id, det: c, step: pc.step, gap: pc.gap});
        } else {
          const tr = activeNow[r];
          const cand = [];
          for (let cc = 0; cc < nD; cc++){
            const it = infos[cc], gap = i - tr.last, gl = Math.min(gap, GAP_DIST_CAP);
            const step = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
            const rw = (it.w + 1) / (tr.w + 1), rh = (it.h + 1) / (tr.h + 1);
            cand.push({det: cc, step, gate: MAX_STEP * gl + 0.05, sizeOk: 0.5 <= rw && rw <= 2.0 && 0.5 <= rh && rh <= 2.0, sc: it.p.score});
          }
          cand.sort((a, b) => a.step - b.step);
          T_.un.push({id: tr.id, gap: i - tr.last, limit: gapLimitFor(tr, infos), lastSc: tr.sc, cand});
        }
      }
    }
      for (let r = 0; r < nT; r++){
        const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;
        if (!pc) continue;
        const tr = activeNow[r], it = infos[c];
        used[c] = true;
        kfUpdate(tr.kf, pc.y, pc.S);
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box; tr.sc = it.p.score;
        /* ★ 红点判据与配对硬门统一（2026-12-08）：同一个阈值、两种用途。
           正常配对能通过硬门 ⇒ step 一定 ≤ 门限 ⇒ 不会亮；只有「物理极限重连」
           这种硬接上的跳变才亮（下面 relink 分支标 true）。原来的写法是
           step > 0.40×gap，与门限差一个 0.05 的容差带，会出现「号没变、红点亮」
           （§17.5：0:12.23 超门 3 毫米那例）。 */
        const viol = pc.step > MAX_STEP * Math.min(pc.gap, GAP_DIST_CAP) + 0.05 + 1e-9;
        if (viol) nViol++;
        maxStep = Math.max(maxStep, pc.step / pc.gap);
        cur.push([tr.id, it.ix, it.iy, viol, it.p]);
      }
    }
    for (let j = 0; j < infos.length; j++){
      if (used[j]) continue;
      const it = infos[j];
      /* ★ 物理极限重连：这个新检测是不是上一帧某个轨迹跳变过来的？
         只看「上一帧（gap=1）消失的轨迹」——gap≥2 实测判别力大幅退化
         （本对色度角中位 8.6° → 40~60°），所以只接相邻帧。 */
      let link = null;
      if (relink && i > 0){
        const edge = courtEdgeDist(it.f);
        const cands = [];
        for (const tr of active){
          if (i - tr.last !== 1) continue;            // 只接上一帧消失的
          const d = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
          if (d <= MAX_STEP + 0.05) continue;         // 门限 1：必须是跳变超极限
          if (d > RELINK_JUMP_MAX) continue;          // 门限 1b：超过就是不同的人
          if (edge <= RELINK_VMAX / fps) continue;     // 门限 2：可能是场边新人
          cands.push({tr, d});
        }
        /* 候选唯一才接（多候选要靠色度）。已被本帧别的检测接走的轨迹
           tr.last 已经是 i，会被上面的 gap!==1 排除，不会被抢两次。 */
        if (cands.length === 1) link = cands[0].tr;
      }
      if (link){
        /* 接回原追踪号：卡尔曼按新位置重置（跳变是噪声不是运动），
           避免把假速度带进下一帧。 */
        link.kf = kfNew(it.f[0], it.f[1]);
        link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box; link.sc = it.p.score;
        used[j] = true;
        nRelink++;
        /* 重连本来就是「跳变超相邻帧物理极限」才接的，所以按统一后的判据它必然亮红点：
           红点的含义 = 这一帧的配对靠物理极限重连硬接，不是正常关联。 */
        nViol++;
        cur.push([link.id, it.ix, it.iy, true, it.p]);
        continue;
      }
      /* ★ 出生分数门（2026-12-09 新增，默认 0 = 关闭）。
         低于这个分数的检测**不许开新号**：它们多半是「半身/截断碎片框」，
         框底当脚点会把地面位置读偏 2~4 m，开出来的号是幽灵轨，之后到处抢检测。
         人标真值实测（170 s，ylp640_256，详见任务书 §18.4）：
           开 0.30 → 追踪号 45→37、串扰 5 个号/32 帧→3 个号/27 帧、
                     ≤5 帧短命号 11→5、平均段长 189→225 帧；
                     代价：0.27% 的检出帧拿不到号（本来就属低分碎片框）。
         ⚠ 开启会改变编号 ⇒ 必须先重跑轨迹、重做缩略图，再把人标按帧迁移过去。 */
      if (BIRTH_MIN_SCORE > 0 && (it.p.score == null || it.p.score < BIRTH_MIN_SCORE)) continue;
      /* 追踪号单调增：nextId 只在分配新轨迹时 +1，重连/关联都只沿用仍在 active 的号 */
      if (CFG.birthMin > 0 && (it.p.score == null || it.p.score < CFG.birthMin)) continue;
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,
                  w: it.w, h: it.h, last: i, box: it.box};
      active.push(tr);
      tr.sc = it.p.score; cur.push([tr.id, it.ix, it.iy, false, it.p]);
    }
    for (let k = active.length - 1; k >= 0; k--){
      if (i - active[k].last > gapLimitFor(active[k], infos)){
        retired.add(active[k].id);
    globalThis.TR[i].deleted.push({id: active[k].id, gap: i - active[k].last});        /* 退役：此后这个号只属于它自己那一段轨迹 */
        active.splice(k, 1);
      }
    }
    
    {
      const T_ = globalThis.TR[i];
      T_.idsByRaw = {};
      for (const row of cur) if (row[4] && row[4].__raw != null) T_.idsByRaw[row[4].__raw] = row[0];
    }
    out.push([t, cur]); foot.push([t, maxStep, nViol]);
  }
  return {tracks: out, foot, nRelink, nIds: nextId - 1, nRetired: retired.size};
}

module.exports = {footPtOf, kfClampAxis, kfNew, kfPredict, kfInnovate, kfUpdate, hungarian, boxContRatio, courtEdgeDist, trackRows};
