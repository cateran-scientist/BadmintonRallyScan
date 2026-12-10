// 自动生成：从 index.html 原样抽取（_t_extract_js2.py），不要手改
const COURT_W = 6.10, COURT_L = 13.40;
const FOOT_K = 0.46;   // v2 口径的踝→脚底外推系数；v3 起不再参与计算，留作旧实验脚本引用
const OCC_CONT = 0.20;
const RELINK_JUMP_MAX = 1.20;
const RELINK_VMAX = 8.0;
const DEDUP_CMIN = 0.4;
const DEDUP_CONT = 0.85;
const DEDUP_TRANS = 0.06;
const DEDUP_SHAPE = 0.12;
const FOOT_TORSO_K = 2.83;
const COR_BETA = 0.6;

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

function poseTorso(p){
  const kp = p && p.kpts;
  if (!kp || kp.length < 17) return null;
  for (const i of [5, 6, 11, 12]) if (!(kp[i][2] >= DEDUP_CMIN)) return null;
  const sh = [(kp[5][0] + kp[6][0]) / 2 * 640, (kp[5][1] + kp[6][1]) / 2 * 360];
  const hp = [(kp[11][0] + kp[12][0]) / 2 * 640, (kp[11][1] + kp[12][1]) / 2 * 360];
  const L = Math.hypot(sh[0] - hp[0], sh[1] - hp[1]);
  if (!(L > 3)) return null;
  return {c: [(sh[0] + hp[0]) / 2, (sh[1] + hp[1]) / 2], L, sh, hp};
}

function poseSkelSame(a, b, ta, tb){
  if (!ta || !tb) return null;
  const ka = a.kpts, kb = b.kpts;
  if (!ka || !kb || ka.length < 17 || kb.length < 17) return null;
  const Hpx = Math.max((a.bbox[3] - a.bbox[1]) * 360, (b.bbox[3] - b.bbox[1]) * 360);
  if (!(Hpx > 1)) return null;
  const shared = [];
  for (let j = 0; j < 17; j++) if (ka[j][2] >= DEDUP_CMIN && kb[j][2] >= DEDUP_CMIN) shared.push(j);
  const trans = Math.hypot(ta.c[0] - tb.c[0], ta.c[1] - tb.c[1]) / Hpx;
  if (shared.length < 4) return {same: false, trans, shape: 9, shared: shared.length};
  let s = 0;
  for (const j of shared){
    const ax = ka[j][0] * 640, ay = ka[j][1] * 360;
    const bx = kb[j][0] * 640, by = kb[j][1] * 360;
    const dx = (ax - ta.c[0]) / ta.L - (bx - tb.c[0]) / tb.L;
    const dy = (ay - ta.c[1]) / ta.L - (by - tb.c[1]) / tb.L;
    s += Math.hypot(dx, dy);
  }
  const shape = s / shared.length;
  return {same: trans <= DEDUP_TRANS && shape <= DEDUP_SHAPE, trans, shape, shared: shared.length};
}

function dedupPoseFrame(ds){
  const keep = [], killed = [];
  let nNoTorso = 0;
  const n = ds.length;
  for (let k = 0; k < n; k++) ds[k].__drop = false;
  if (n <= 1){ return {keep: ds.slice(), killed, nNoTorso}; }
  const T = new Map();
  for (const p of ds) T.set(p, poseTorso(p));
  const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const order = ds.map((p, i) => i).sort((i, j) => (ds[j].score || 0) - (ds[i].score || 0));
  for (const i of order){
    const a = ds[i];
    /* 没有骨架的检测（老数据 / 别的变体）无从判断 ⇒ 保留，不能因为「判不了」就整帧清空 */
    if (!a.kpts || a.kpts.length < 17){ keep.push(i); continue; }
    if (!T.get(a)){                       /* 躯干算不出 ⇒ 直接丢（用户 12-09 拍板） */
      a.__drop = true; nNoTorso++; killed.push(a); continue;
    }
    const ba = a.bbox, aa = area(ba);
    if (aa <= 0){ a.__drop = true; killed.push(a); continue; }
    let hit = false;
    for (const j of keep){
      const b = ds[j], bb = b.bbox;
      const ix = Math.max(0, Math.min(ba[2], bb[2]) - Math.max(ba[0], bb[0]));
      const iy = Math.max(0, Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]));
      if (ix <= 0 || iy <= 0) continue;
      if ((ix * iy) / Math.min(aa, area(bb)) < DEDUP_CONT) continue;
      const r = poseSkelSame(a, b, T.get(a), T.get(b));
      if (!r || !r.same) continue;
      hit = true; break;
    }
    if (hit){ a.__drop = true; killed.push(a); } else keep.push(i);
  }
  keep.sort((x, y) => x - y);
  return {keep: keep.map(i => ds[i]), killed, nNoTorso};
}

function poseFootOf(p, tor){
  const b = p.bbox, kp = p.kpts;
  let tx = (b[0] + b[2]) / 2;
  if (kp && kp.length >= 17){
    let s = 0, m = 0;
    for (const i of [5, 6, 11, 12]) if (kp[i][2] >= 0.2){ s += kp[i][0]; m++; }
    if (m >= 2) tx = s / m;
  }
  if (kp && kp.length >= 17 && kp[15][2] >= 0.2 && kp[16][2] >= 0.2){
    const a = Math.abs(kp[15][1] - kp[16][1]) / 2;
    return {ix: tx, iy: b[3] - a, src: 'ankle'};
  }
  if (tor) return {ix: tx, iy: (tor.sh[1] + FOOT_TORSO_K * tor.L) / 360, src: 'est'};
  return {ix: tx, iy: b[3], src: 'box'};
}

function trackRows(rows, measureOf, relink){
  const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;
  /* ★ 2026-12-07 用户要求：追踪号严禁复用（一次运行里只能单调增）。
     遮挡只放宽**时间**，不放宽**距离** —— 距离一律按 min(gap, GAP_DIST_CAP) 算。 */
  const GAP_DIST_CAP = 3;                 /* 0.40×3+0.05 = 1.25 m，超过就不认是同一个人 */
  /* ★ 新轨迹的出生分数门：低于它的框不许开新号（只能去挂已有号）。
     0.35 是实测拐点：号 45→30、短命号大幅减少，代价 0.3% 的低分碎片框拿不到号。 */
  const BIRTH_MIN_SCORE = 0.35;
  /* 概率项权重：代价单位是米，0.05 米 ≈ 一个拳头的偏置。实测 0/0.05/0.1/0.25 四档结果
     完全一样 —— 物理极限门内每条轨迹几乎只有一个候选点，概率根本没机会翻盘。
     保留它只为将来门放宽时别退化成「纯距离」。 */
  const PROB_W = 0.05;
  /* 量测噪声容差（像素）：脚点 y 是从框底/踝推出来的，模型抖动 2~3 px。远端 1 px
     = 0.29 m（近端只有 0.05 m）⇒ 同一个 1.25 m 物理极限门，在远端等效只有 4 px，
     2 px 抖动就断链。实测容差 1.4 px 最好；1.8 px 起会出一次 cici/吴 换人（1246 帧），
     所以这里写死 1.4，不要再放大。 */
  const GATE_PX = 1.4;
  const active = [];
  const retired = new Set();              /* 已退役的追踪号：永不再分配、也不许复活 */
  let nextId = 1, nDedup = 0, nNoTorso = 0;
  const out = [], foot = [];
  let nRelink = 0, nBirthBlocked = 0;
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
    const t = rows[i][0], all = rows[i][1] || [];
    const dd = dedupPoseFrame(all);
    nDedup += dd.killed.length;
    nNoTorso += dd.nNoTorso;
    const boxes = dd.keep;
    const infos = [];
    for (const p of boxes){
      const m = measureOf(p);
      if (!m) continue;
      const tor = poseTorso(p);
      const fp = poseFootOf(p, tor);
      infos.push({p, f: m.f, w: m.w, h: m.h, ix: fp.ix, iy: fp.iy, box: m.box,
                  mpp: m.mpp || 0, src: fp.src,
                  score: p.score == null ? 0.5 : p.score});
    }
    /* tri 预测：最后两个观测连直线外推（用户 12-09：先用 tri 做默认，别在预测上花力气） */
    for (const tr of active){
      const gap = i - tr.last;
      let vx = 0, vy = 0;
      if (tr.z2 && tr.f2 != null && tr.last > tr.f2){
        const d = tr.last - tr.f2;
        vx = (tr.z[0] - tr.z2[0]) / d;
        vy = (tr.z[1] - tr.z2[1]) / d;
      }
      tr.pred = [tr.z[0] + vx * gap, tr.z[1] + vy * gap];
    }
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
            const gl = Math.min(gap, GAP_DIST_CAP);
            const step = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
            const sizeOk = 0.5 <= (it.w + 1) / (tr.w + 1) <= 2.0 &&
                           0.5 <= (it.h + 1) / (tr.h + 1) <= 2.0;
            const gate = MAX_STEP * gl + 0.05 + GATE_PX * it.mpp;
            if (step > gate || !sizeOk){
              C[r][c] = BIG;
            } else {
              C[r][c] = Math.hypot(it.f[0] - tr.pred[0], it.f[1] - tr.pred[1]) +
                        PROB_W * (1 - it.score);
              pinfo[r][c] = {step, gap};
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
        /* 修正脚点：预测与实测折中。落盘给下游用（球落/击球判定读的是位置，不是框）。 */
        it.p.__cor = [tr.pred[0] + COR_BETA * (it.f[0] - tr.pred[0]),
                      tr.pred[1] + COR_BETA * (it.f[1] - tr.pred[1])];
        it.p.__fsrc = it.src;
        tr.z2 = tr.z; tr.f2 = tr.last;
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
        /* ★ 红点判据与配对硬门统一（2026-12-08）：同一个阈值、两种用途。
           正常配对能通过硬门 ⇒ step 一定 ≤ 门限 ⇒ 不会亮；只有「物理极限重连」
           这种硬接上的跳变才亮（下面 relink 分支标 true）。 */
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
        /* 接回原追踪号：位置按新检测重置（跳变是噪声不是运动），
           避免把假速度带进下一帧。 */
        link.z2 = link.z; link.f2 = link.last;
        link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;
        link.pred = it.f;
        used[j] = true;
        nRelink++;
        it.p.__cor = it.f.slice();
        it.p.__fsrc = it.src;
        /* 重连本来就是「跳变超相邻帧物理极限」才接的，所以按统一后的判据它必然亮红点：
           红点的含义 = 这一帧的配对靠物理极限重连硬接，不是正常关联。 */
        nViol++;
        cur.push([link.id, it.ix, it.iy, true, it.p]);
        continue;
      }
      if (it.score < BIRTH_MIN_SCORE){ nBirthBlocked++; continue; }
      /* 追踪号单调增：nextId 只在分配新轨迹时 +1，重连/关联都只沿用仍在 active 的号 */
      const tr = {id: nextId++, z: it.f, z2: null, f2: null,
                  w: it.w, h: it.h, last: i, box: it.box, pred: it.f};
      it.p.__cor = it.f.slice();
      it.p.__fsrc = it.src;
      active.push(tr);
      cur.push([tr.id, it.ix, it.iy, false, it.p]);
    }
    for (let k = active.length - 1; k >= 0; k--){
      if (i - active[k].last > gapLimitFor(active[k], infos)){
        retired.add(active[k].id);        /* 退役：此后这个号只属于它自己那一段轨迹 */
        active.splice(k, 1);
      }
    }
    out.push([t, cur]); foot.push([t, maxStep, nViol]);
  }
  return {tracks: out, foot, nRelink, nIds: nextId - 1, nRetired: retired.size,
          nDedup, nNoTorso, nBirthBlocked};
}

module.exports = {footPtOf, kfClampAxis, kfNew, kfPredict, kfInnovate, kfUpdate, hungarian, boxContRatio, courtEdgeDist, poseTorso, poseSkelSame, dedupPoseFrame, poseFootOf, trackRows};
