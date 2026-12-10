function courtZones(){
  const L = lineByType('left'), R = lineByType('right'), N = lineByType('net');
  if (!L || !R || !N) return null;
  const NL = courtIntersect(N, L), NR = courtIntersect(N, R);
  const NB = lineByType('near') || borderLine(1.0);
  const FB = lineByType('far') || borderLine(0.0);
  const nBL = courtIntersect(NB, L), nBR = courtIntersect(NB, R);
  const fBL = courtIntersect(FB, L), fBR = courtIntersect(FB, R);
  if (!NL || !NR || !nBL || !nBR || !fBL || !fBR) return null;
  return {court: [nBL, nBR, fBR, fBL], far: [NL, NR, fBR, fBL],
          near: [nBL, nBR, NR, NL], netL: NL, netR: NR};
}

function lineByType(type){
  let best = null, bl = -1;
  for (const l of courtData.lines){
    if (l.type !== type) continue;
    const ln = lineLen(l);
    if (ln > bl){ bl = ln; best = l; }
  }
  return best;
}

function courtIntersect(a, b){
  const [a1, b1, c1] = lineEq(a), [a2, b2, c2] = lineEq(b);
  const det = a1 * b2 - a2 * b1;
  if (Math.abs(det) < 1e-9) return null;
  return [(b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det];
}

function solveLinear(A, b){
  const n = b.length;
  for (let i = 0; i < n; i++){
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    if (Math.abs(A[p][i]) < 1e-12) return null;
    [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
    const d = A[i][i];
    for (let c = i; c < n; c++) A[i][c] /= d;
    b[i] /= d;
    for (let r = 0; r < n; r++){
      if (r === i) continue;
      const f = A[r][i];
      if (!f) continue;
      for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  return b;
}

function homographyFromPairs(src, dst){
  const A = [], b = [];
  for (let i = 0; i < 4; i++){
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]); b.push(v);
  }
  const h = solveLinear(A, b);
  return h ? [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]] : null;
}

function homographyFromCourt(z){
  return homographyFromPairs([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]], z.court);
}

function inv3(H){
  const a = H[0][0], b = H[0][1], c = H[0][2], d = H[1][0], e = H[1][1],
        f = H[1][2], g = H[2][0], h = H[2][1], i = H[2][2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const id = 1 / det;
  return [[A * id, -(b * i - c * h) * id, (b * f - c * e) * id],
          [B * id, (a * i - c * g) * id, -(a * f - c * d) * id],
          [C * id, -(a * h - b * g) * id, (a * e - b * d) * id]];
}

function applyH(H, x, y){
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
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
        link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;
        used[j] = true;
        nRelink++;
        cur.push([link.id, it.ix, it.iy, false, it.p]);
        continue;
      }
      /* 追踪号单调增：nextId 只在分配新轨迹时 +1，重连/关联都只沿用仍在 active 的号 */
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,
                  w: it.w, h: it.h, last: i, box: it.box};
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
  return {tracks: out, foot, nRelink, nIds: nextId - 1, nRetired: retired.size};
}

function solve3(A, b){
  const M = A.map((r, i) => [r[0], r[1], r[2], b[i]]);
  for (let i = 0; i < 3; i++){
    let p = i;
    for (let r = i + 1; r < 3; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
    if (Math.abs(M[p][i]) < 1e-12) return null;
    const tmp = M[i]; M[i] = M[p]; M[p] = tmp;
    const d = M[i][i];
    for (let c = i; c < 4; c++) M[i][c] /= d;
    for (let r = 0; r < 3; r++){
      if (r === i) continue;
      const f = M[r][i]; if (!f) continue;
      for (let c = i; c < 4; c++) M[r][c] -= f * M[i][c];
    }
  }
  return [M[0][3], M[1][3], M[2][3]];
}

function fixCam(){
  const z = courtZones(); if (!z) return null;
  const Hg = homographyFromCourt(z); if (!Hg) return null;
  const Hn = homographyFromNetPlane();
  const P = Hn ? cameraFromPlanes(Hg, Hn) : null;
  if (!P) return null;
  const col = i => [P[0][i], P[1][i], P[2][i]];
  return {P, c1: col(0), c2: col(1), c3: col(2), p4: col(3), Hg};
}

function groundAtZ(cam, u, v, z){
  const {c1, c2, c3, p4} = cam;
  /* 图像齐次 [u·W, v·W, W] = c1·X + c2·Y + c3·z + p4
     ⇒ c1·X + c2·Y − [u,v,1]·W = −c3·z − p4 */
  const A = [[c1[0], c2[0], -u], [c1[1], c2[1], -v], [c1[2], c2[2], -1]];
  const b = [-c3[0] * z - p4[0], -c3[1] * z - p4[1], -c3[2] * z - p4[2]];
  const s = solve3(A, b);
  if (!s || !isFinite(s[0]) || !isFinite(s[1])) return null;
  return [s[0], s[1]];
}

function fixEmit(d, swing){
  const s = swing ? FIX_SIG_SWING : FIX_SIG_STILL;
  return -0.5 * (d / s) * (d / s) - Math.log(s);
}

function fixTrans(a, b){
  let c = 0;
  if (a !== b) c += FIX_SWITCH;
  if (a[0] + a[1] === 2) c += FIX_AIR;
  if (b[0] + b[1] === 2) c += FIX_AIR;
  return c;
}

function fixViterbi(trL, trR){
  /* trL/trR: {帧号: [像素x, 像素y]}。返回 {L:{帧号:是否支撑}, R:{...}} */
  const idx = Object.keys(trL).map(Number).filter(i => i in trR).sort((a, b) => a - b);
  if (idx.length < 4) return null;
  const dL = {}, dR = {};
  for (let k = 1; k < idx.length; k++){
    const a = idx[k - 1], b = idx[k];
    if (b - a !== 1) continue;
    dL[b] = Math.hypot(trL[b][0] - trL[a][0], trL[b][1] - trL[a][1]);
    dR[b] = Math.hypot(trR[b][0] - trR[a][0], trR[b][1] - trR[a][1]);
  }
  const seq = idx.filter(i => i in dL);
  if (seq.length < 4) return null;
  const n = seq.length, S = 4;
  const cost = [], back = [];
  for (let k = 0; k < n; k++){
    const i = seq[k];
    const e = FIX_STATES.map(s => fixEmit(dL[i], s[0]) + fixEmit(dR[i], s[1]));
    const c = new Array(S).fill(0), bk = new Array(S).fill(0);
    if (k === 0){ for (let j = 0; j < S; j++) c[j] = e[j]; }
    else {
      for (let j = 0; j < S; j++){
        let best = -Infinity, bm = 0;
        for (let m = 0; m < S; m++){
          const v = cost[k - 1][m] - fixTrans(FIX_STATES[m], FIX_STATES[j]);
          if (v > best){ best = v; bm = m; }
        }
        c[j] = best + e[j]; bk[j] = bm;
      }
    }
    cost.push(c); back.push(bk);
  }
  let s = 0;
  for (let j = 1; j < S; j++) if (cost[n - 1][j] > cost[n - 1][s]) s = j;
  const path = [s];
  for (let k = n - 1; k > 0; k--) path.push(back[k][path[path.length - 1]]);
  path.reverse();
  const out = {L: {}, R: {}};
  for (let k = 0; k < n; k++){
    out.L[seq[k]] = FIX_STATES[path[k]][0] === 0;
    out.R[seq[k]] = FIX_STATES[path[k]][1] === 0;
  }
  /* 强制最短支撑段 */
  for (const f of ['L', 'R']){
    let cur = [];
    for (const i of seq){
      if (out[f][i]) cur.push(i);
      else {
        if (cur.length && cur.length < FIX_MINRUN) for (const j of cur) out[f][j] = false;
        cur = [];
      }
    }
    if (cur.length && cur.length < FIX_MINRUN) for (const j of cur) out[f][j] = false;
  }
  return out;
}

function fixAnchor(cam, tr, flags, z){
  const keys = Object.keys(tr).map(Number).sort((a, b) => a - b);
  const runs = [];
  let cur = [];
  for (const i of keys){
    if (flags[i]) cur.push(i);
    else { if (cur.length){ runs.push([cur[0], cur[cur.length - 1]]); cur = []; } }
  }
  if (cur.length) runs.push([cur[0], cur[cur.length - 1]]);
  const anc = [];
  for (const [i0, i1] of runs){
    const pts = [];
    for (let i = i0; i <= i1; i++){
      if (!(i in tr)) continue;
      const g = groundAtZ(cam, tr[i][0], tr[i][1], z);
      if (g) pts.push(g);
    }
    if (!pts.length) continue;
    const sx = pts.map(p => p[0]).sort((a, b) => a - b);
    const sy = pts.map(p => p[1]).sort((a, b) => a - b);
    anc.push({i0, i1, x: sx[Math.floor(sx.length / 2)], y: sy[Math.floor(sy.length / 2)]});
  }
  if (!anc.length) return null;
  const pf = {};
  for (const i of keys){
    const hit = anc.find(a => a.i0 <= i && i <= a.i1);
    if (hit){ pf[i] = [hit.x, hit.y]; continue; }
    const pv = anc.filter(a => a.i1 < i), nx = anc.filter(a => a.i0 > i);
    if (pv.length && nx.length){
      const a = pv[pv.length - 1], b = nx[0];
      const w = (i - a.i1) / (b.i0 - a.i1);
      pf[i] = [a.x + w * (b.x - a.x), a.y + w * (b.y - a.y)];
    } else if (pv.length){ const a = pv[pv.length - 1]; pf[i] = [a.x, a.y]; }
    else { const b = nx[0]; pf[i] = [b.x, b.y]; }
  }
  return pf;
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

const COURT_W = 6.10, COURT_L = 13.40;

const RELINK_JUMP_MAX = 1.20, RELINK_VMAX = 8.0;

const OCC_CONT = 0.20;

const KF_F = [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]];

const KF_FT = [[1, 0, 0], [1, 1, 0], [0.5, 1, 1]];

const KF_Q = (() => { const q = 1e-7; return [[q/20, q/8, q/6],[q/8, q/3, q/2],[q/6, q/2, q]]; })();

const KF_R = 0.12 * 0.12;

const KF_VMAX = 12 / 30, KF_AMAX = 5.5 / (30 * 30);

const FIX_ZA = 0.08, FIX_SIG_KP = 2.5, FIX_SIG_STILL = FIX_SIG_KP * Math.SQRT2;

const FIX_SIG_SWING = 18.0, FIX_SWITCH = 2.2, FIX_AIR = 0.5, FIX_MINRUN = 5, FIX_TRI_K = 3;

const FIX_STATES = [[0, 0], [0, 1], [1, 0], [1, 1]];

function mat3mul(a,b){const r=[[0,0,0],[0,0,0],[0,0,0]];for(let i=0;i<3;i++)for(let j=0;j<3;j++)for(let k=0;k<3;k++)r[i][j]+=a[i][k]*b[k][j];return r;}


let _courtData = null;
function lineByType(t){
  if (!_courtData) return null;
  const L = _courtData.lines.filter(l => l.type === t);
  if (!L.length) return null;
  L.sort((a,b)=>Math.hypot(b.p2[0]-b.p1[0],b.p2[1]-b.p1[1])-Math.hypot(a.p2[0]-a.p1[0],a.p2[1]-a.p1[1]));
  return L[0];
}
function lineEq(l){ const [x1,y1]=l.p1,[x2,y2]=l.p2; return [y2-y1, x1-x2, x2*y1-x1*y2]; }
function courtIntersect(a, b){
  if (!a || !b) return null;
  const [a1,b1,c1]=lineEq(a),[a2,b2,c2]=lineEq(b); const det=a1*b2-a2*b1;
  if (Math.abs(det) < 1e-12) return null;
  return [(b1*c2-b2*c1)/det, (c1*a2-c2*a1)/det];
}
function courtZones(){
  const L=lineByType('left'), R=lineByType('right'), N=lineByType('net');
  if (!L||!R||!N) return null;
  const NL=courtIntersect(N,L), NR=courtIntersect(N,R);
  const NB=lineByType('near'), FB=lineByType('far');
  if (!NB||!FB) return null;
  const nBL=courtIntersect(NB,L), nBR=courtIntersect(NB,R);
  const fBL=courtIntersect(FB,L), fBR=courtIntersect(FB,R);
  if (!NL||!NR||!nBL||!nBR||!fBL||!fBR) return null;
  return {court:[nBL,nBR,fBR,fBL], netL:NL, netR:NR};
}
function homographyFromCourt(z){
  return homographyFromPairs([[0,0],[COURT_W,0],[COURT_W,COURT_L],[0,COURT_L]], z.court);
}
function netPlaneCorners(){
  const N=lineByType('net'), B=lineByType('net_band');
  const L=lineByType('post_l'), R=lineByType('post_r');
  if (!N||!B||!L||!R) return null;
  const bl=courtIntersect(N,L), br=courtIntersect(N,R);
  const tr=courtIntersect(B,R), tl=courtIntersect(B,L);
  if (!bl||!br||!tr||!tl) return null;
  return {bl,br,tr,tl};
}
function homographyFromNetPlane(){
  const np = netPlaneCorners(); if (!np) return null;
  return homographyFromPairs([[0,0],[COURT_W,0],[COURT_W,1.55],[0,1.55]], [np.bl,np.br,np.tr,np.tl]);
}
function cameraFromPlanes(Hg, Hn){
  const col=(H,i)=>[H[0][i],H[1][i],H[2][i]];
  const g1=col(Hg,0), g2=col(Hg,1), g3=col(Hg,2);
  const n1=col(Hn,0), n2=col(Hn,1), n3=col(Hn,2);
  const target=[6.70*g2[0]+g3[0], 6.70*g2[1]+g3[1], 6.70*g2[2]+g3[2]];
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const den=dot(n1,n1)+dot(n3,n3);
  if (Math.abs(den)<1e-12) return null;
  const s=(dot(n1,g1)+dot(n3,target))/den;
  const p3=[s*n2[0], s*n2[1], s*n2[2]];
  return [[g1[0],g2[0],p3[0],g3[0]],[g1[1],g2[1],p3[1],g3[1]],[g1[2],g2[2],p3[2],g3[2]]];
}
function fixCam(){
  const z=courtZones(); if(!z) return null;
  const Hg=homographyFromCourt(z); if(!Hg) return null;
  const Hn=homographyFromNetPlane();
  const P=Hn?cameraFromPlanes(Hg,Hn):null;
  if(!P) return null;
  const col=i=>[P[0][i],P[1][i],P[2][i]];
  return {P,c1:col(0),c2:col(1),c3:col(2),p4:col(3),Hg};
}
function courtTrackerHi(){
  const z=courtZones(); if(!z) return null;
  const Hg=homographyFromCourt(z);
  return Hg?inv3(Hg):null;
}
function setCourt(d){ _courtData = d; }
module.exports = {trackRows, footPtOf, fixViterbi, fixAnchor, groundAtZ, fixCam,
                  kfNew, kfPredict, kfInnovate, kfUpdate, courtTrackerHi, applyH,
                  setCourt, COURT_W, COURT_L,
                  FIX_ZA, FIX_MINRUN, FIX_TRI_K};
