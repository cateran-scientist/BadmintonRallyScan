/* 新追踪流程（2026-12-09 用户拍板）的离线实现，供 _t_exp12.cjs 实验；定稿后原样搬进 index.html。
 *
 * 流程：
 *   ① 第二步检出的**全部**框都参与去重（不看分数）
 *   ② 先找几何重叠的框对，再用骨架判「是不是同一帧的同一个身体」
 *        · 躯干 = 肩中点(5,6) → 髋中点(11,12)，四个点都要 conf ≥0.4，躯干长 >3 px
 *        · 整体平移 = 两个躯干中心的距离 ÷ 两个框里较高的那个（判别力 5.3 倍）
 *        · 形状差 = 各关节先减躯干中心、再除躯干长，逐点比的均值（缩放+对齐后）
 *        · 判据：平移 ≤0.06 且 形状差 ≤0.12 ⇒ 同一身体，丢低分那个
 *        · 躯干算不出（含没有髋）⇒ **直接丢这个框**（用户 12-09 20:0x 拍板）
 *   ③ 每个留下来的框算候选脚点（带来源标记）：
 *        · 两踝都 conf ≥0.2 ⇒ 老口径 v3（框底 − 半踝高差）
 *        · 踝缺失 ⇒ 用骨架估「全框人形的框底线」= 肩中点 y + 2.83×躯干长（_t_foot_est.py 标定：
 *          18597 条完整人形中位 2.826，5%~95% 2.627~3.024，按框高分档 2.81~2.90 稳定）
 *   ④ 候选轨迹 = active 池里这帧还能活的轨迹；预测用 tri（最后两点连直线外推）
 *        代价 = 到预测点的距离(米) + PW×(1−分数)     ← 位置是主项，概率只当平局偏置
 *        到「最后实测位置」的距离超物理极限（0.40 m/帧 × min(gap,3) + 0.05）⇒ 代价无穷
 *   ⑤ 匈牙利；配上 ⇒ 续命并落「修正脚点」（预测与实测折中）；没配上 ⇒ 回 active 池；
 *      没配上的候选点过出生门才开新号
 */
const W = 640, H = 360;
const CMIN = 0.4;          // 去重用的关节可信度
const ANK_MIN = 0.2;       // 脚点用的踝可信度（与 _foot_point 一致）
const FOOT_TORSO_K = 2.83; // 框底 = 肩中点 y + K×躯干长（完整人形实测中位 2.826）
const COR_BETA = 0.6;      // 修正脚点 = 预测 + β×(实测−预测)

function px(kp, i){ return [kp[i][0] * W, kp[i][1] * H]; }

/* 躯干：肩中点、髋中点、躯干长（640×360 像素）。任一不可信 ⇒ null。 */
function torsoOf(p){
  const kp = p && p.kpts;
  if (!kp || kp.length < 17) return null;
  for (const i of [5, 6, 11, 12]) if (!(kp[i][2] >= CMIN)) return null;
  const sh = [(kp[5][0] + kp[6][0]) / 2 * W, (kp[5][1] + kp[6][1]) / 2 * H];
  const hp = [(kp[11][0] + kp[12][0]) / 2 * W, (kp[11][1] + kp[12][1]) / 2 * H];
  const L = Math.hypot(sh[0] - hp[0], sh[1] - hp[1]);
  if (!(L > 3)) return null;
  return {c: [(sh[0] + hp[0]) / 2, (sh[1] + hp[1]) / 2], L, sh, hp};
}

/* 两框骨架是不是同一帧的同一个身体。返回 {same, trans, shape, shared} 或 null（躯干算不出）。 */
function skelSame(a, b, ta, tb, thr){
  if (!ta || !tb) return null;
  const ka = a.kpts, kb = b.kpts;
  const Hpx = Math.max((a.bbox[3] - a.bbox[1]) * H, (b.bbox[3] - b.bbox[1]) * H);
  if (!(Hpx > 1)) return null;
  const shared = [];
  for (let j = 0; j < 17; j++) if (ka[j][2] >= CMIN && kb[j][2] >= CMIN) shared.push(j);
  const trans = Math.hypot(ta.c[0] - tb.c[0], ta.c[1] - tb.c[1]) / Hpx;
  if (shared.length < 4) return {same: false, trans, shape: 9, shared: shared.length};
  let s = 0;
  for (const j of shared){
    const pa = px(ka, j), pb = px(kb, j);
    const x = (pa[0] - ta.c[0]) / ta.L - (pb[0] - tb.c[0]) / tb.L;
    const y = (pa[1] - ta.c[1]) / ta.L - (pb[1] - tb.c[1]) / tb.L;
    s += Math.hypot(x, y);
  }
  const shape = s / shared.length;
  return {same: trans <= thr.TRANS && shape <= thr.SHAPE, trans, shape, shared: shared.length};
}

/* 同帧去重。返回 {keep: 保留的框（保持原始顺序）, killed: [{p, why, trans, shape, shared}]} */
function dedupFrame(ds, thr){
  thr = thr || {CONT: 0.85, TRANS: 0.06, SHAPE: 0.12};
  const T = new Map();
  for (const p of ds) T.set(p, torsoOf(p));
  const order = ds.map((p, i) => i).sort((i, j) => (ds[j].score || 0) - (ds[i].score || 0));
  const keep = [], killed = [];
  const DROP_NT = thr.DROP_NT !== 0;
  const NT_CONT = thr.NT_CONT == null ? 1.01 : thr.NT_CONT;  /* >1 表示不做几何去重 */
  const NT_ANK = thr.NT_ANK === 1;
  const NT_ANY = thr.NT_ANY !== 0;   /* 1=与同帧任何框比（README 口径）；0=只与已保留的框比 */
  const STRICT = thr.STRICT !== 0;   /* 1=包含度必须严格大于门槛（README「>0.5」） */
  const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  for (const i of order){
    const a = ds[i];
    if (!T.get(a)){
      if (DROP_NT){ killed.push({p: a, why: 'no_torso'}); continue; }
      /* README 口径：躯干算不出时，与同帧**任何框**的包含度都 < 0.60 才保留，否则丢弃。 */
      let dup = null, dc = 0;
      if (NT_CONT <= 1){
        const ba = a.bbox, aa = area(ba);
        const pool = NT_ANY ? ds.map((p, k) => k).filter(k => ds[k] !== a) : keep;
        for (const j of pool){
          const b = ds[j], bb = b.bbox;
          const ix = Math.max(0, Math.min(ba[2], bb[2]) - Math.max(ba[0], bb[0]));
          const iy = Math.max(0, Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]));
          if (ix <= 0 || iy <= 0) continue;
          const c = (ix * iy) / Math.min(aa, area(bb));
          if (c >= NT_CONT && c > dc){ dup = b; dc = c; }
        }
      }
      if (dup){ killed.push({p: a, why: 'no_torso_dup', by: dup, cont: dc}); continue; }
      if (NT_ANK && !(a.kpts && a.kpts[15][2] >= ANK_MIN && a.kpts[16][2] >= ANK_MIN)){
        killed.push({p: a, why: 'no_torso_noankle'}); continue;
      }
      keep.push(i); continue;
    }
    const ba = a.bbox, aa = area(ba);
    if (aa <= 0){ killed.push({p: a, why: 'zero_area'}); continue; }
    let hit = null;
    for (const j of keep){
      const b = ds[j], bb = b.bbox;
      const ix = Math.max(0, Math.min(ba[2], bb[2]) - Math.max(ba[0], bb[0]));
      const iy = Math.max(0, Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]));
      if (ix <= 0 || iy <= 0) continue;
      const c = (ix * iy) / Math.min(aa, area(bb));
      if (STRICT ? c <= thr.CONT : c < thr.CONT) continue;
      const r = skelSame(a, b, T.get(a), T.get(b), thr);
      if (!r || !r.same) continue;
      hit = {p: a, why: 'skel', trans: r.trans, shape: r.shape, shared: r.shared, by: b};
      break;
    }
    if (hit) killed.push(hit); else keep.push(i);
  }
  keep.sort((x, y) => x - y);
  return {keep: keep.map(i => ds[i]), killed, torsos: T};
}

/* 候选脚点 + 可信度来源。返回 {ix, iy, src: 'ankle'|'est', q}。 */
function footOf(p, tor){
  const b = p.bbox, kp = p.kpts;
  let tx = (b[0] + b[2]) / 2 * W;
  if (kp && kp.length >= 17){
    let s = 0, n = 0;
    for (const i of [5, 6, 11, 12]) if (kp[i][2] >= ANK_MIN){ s += kp[i][0]; n++; }
    if (n >= 2) tx = s / n * W;
  }
  let y, src, q;
  const ank = kp && kp.length >= 17 && kp[15][2] >= ANK_MIN && kp[16][2] >= ANK_MIN;
  if (ank){
    const a = Math.abs(kp[15][1] - kp[16][1]) / 2 * H;
    y = b[3] * H - a;
    src = 'ankle'; q = 1.0;
  } else if (tor){
    y = tor.sh[1] + FOOT_TORSO_K * tor.L;   // 全框人形的框底线（骨架估）
    src = 'est'; q = 0.6;
  } else {
    y = b[3] * H; src = 'box'; q = 0.3;
  }
  return {ix: tx / W, iy: y / H, src, q};
}

function trackRows2(rows, measureOf, opt){
  opt = opt || {};
  const BIRTH = opt.BIRTH == null ? 0.35 : opt.BIRTH;
  const PW = opt.PW == null ? 0.05 : opt.PW;          // 概率项权重（代价单位=米）
  const GATE_PX = opt.GATE_PX == null ? 1.4 : opt.GATE_PX;  // 物理极限门里折算的脚点噪声（像素）
  const THR = {CONT: opt.CONT == null ? 0.85 : opt.CONT,
               TRANS: opt.TRANS == null ? 0.06 : opt.TRANS,
               SHAPE: opt.SHAPE == null ? 0.12 : opt.SHAPE,
               DROP_NT: opt.DROP_NT == null ? 1 : opt.DROP_NT,
               NT_CONT: opt.NT_CONT,
               NT_ANK: opt.NT_ANK,
               NT_ANY: opt.NT_ANY,
               STRICT: opt.STRICT};
  const MAX_STEP = 0.40, GAP_DIST_CAP = 3, MAX_GAP = 8, MAX_GAP_OCC = 30;
  const RELINK = opt.RELINK !== 0;
  const DEDUP = opt.DEDUP !== 0;
  const active = [], retired = new Set();
  let nextId = 1, nDedup = 0, nNoTorso = 0;
  const DIAG = {nRow: 0, nRowMulti: 0, nRowTie: 0, nCell: 0};   // 每行（轨迹）可行候选点数分布
  const out = [], foot = [];
  let nRelink = 0, nBirthBlocked = 0;
  let fps = 30;
  for (let i = 1; i < rows.length && i < 200; i++){
    const dt = rows[i][0] - rows[i - 1][0];
    if (dt > 1e-4 && dt < 0.5){ fps = 1 / dt; break; }
  }
  const contOf = (a, b) => {
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
    const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const ar = (a[2] - a[0]) * (a[3] - a[1]);
    return ar > 1e-9 ? (w * h) / ar : 0;
  };
  const gapLimitFor = (tr, infos) => {
    const lb = tr.box;
    if (lb && infos) for (const it of infos)
      if (it.box && contOf(lb, it.box) >= 0.20) return MAX_GAP_OCC;
    return MAX_GAP;
  };

  for (let i = 0; i < rows.length; i++){
    const t = rows[i][0];
    let boxes = rows[i][1] || [];
    if (DEDUP){
      const r = dedupFrame(boxes, THR);
      boxes = r.keep;
      nDedup += r.killed.length;
      nNoTorso += r.killed.filter(k => k.why === 'no_torso').length;
    }
    const infos = [];
    for (const p of boxes){
      const m = measureOf(p);
      if (!m) continue;
      const tor = torsoOf(p);
      const fp = footOf(p, tor);
      /* 脚点用 estimate 时，横向/纵向都替换成估出来的那个 */
      let f = m.f, ix = m.ix, iy = m.iy;
      if (fp.src !== 'ankle'){
        ix = fp.ix; iy = fp.iy;
        const q = opt.reproj ? opt.reproj(ix, iy) : null;
        if (q) f = q;
      }
      if (!f || !isFinite(f[0]) || !isFinite(f[1])) continue;
      let mpp = 0;
      if (opt.reproj){
        const a = opt.reproj(ix, iy), b = opt.reproj(ix, Math.min(1, iy + 1 / H));
        if (a && b) mpp = Math.hypot(a[0] - b[0], a[1] - b[1]);
      }
      infos.push({p, f, w: m.w, h: m.h, ix, iy, box: m.box, mpp,
                  score: p.score == null ? 0.5 : p.score, q: fp.q, src: fp.src,
                  pred: null, cor: null});
    }
    /* tri 预测：最后两点连直线外推 */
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
            /* 量测噪声容差：脚点 y 是从框底/踝推出来的，模型抖动约 2~3 px；
               远端 1 px 折算 0.29 m（近端 0.05 m）⇒ 同一个物理极限门在远端等效于 0.9 m，
               必须按当地「1 px = 几米」把噪声折进去，否则远端 2 px 抖动就断链。 */
            const gate = MAX_STEP * gl + 0.05 + GATE_PX * it.mpp;
            if (step > gate || !sizeOk){
              C[r][c] = BIG;
            } else {
              const d = Math.hypot(it.f[0] - tr.pred[0], it.f[1] - tr.pred[1]);
              /* 位置是主项；概率只当平局偏置（PW 默认 0.05 米 ≈ 5 cm） */
              C[r][c] = d + PW * (1 - it.score);
              pinfo[r][c] = {step, gap, d};
            }
          } else if (r < nT || c < nD){
            C[r][c] = UNMATCH;
          } else {
            C[r][c] = 0;
          }
        }
      }
      const asg = hungarian(C);
      if (opt.dbgFrame != null && opt.dbgFrame === i){
        console.log('[dbg] 帧', i, '轨迹', nT, '检测', nD, '分配', asg.slice(0, nT).join(','));
        for (let r = 0; r < nT; r++){
          console.log('  tr#' + activeNow[r].id + ' z=(' + activeNow[r].z.map(v => v.toFixed(2)) + ') last=' + activeNow[r].last + ' → ' + asg[r]);
          for (let c = 0; c < nD; c++) console.log('       det' + c + ' C=' + (C[r][c] >= BIG ? 'BIG' : C[r][c].toFixed(3)));
        }
      }
      for (let r = 0; r < nT; r++){
        let nOk = 0, best = Infinity, sec = Infinity;
        for (let c = 0; c < nD; c++){
          if (C[r][c] >= BIG) continue;
          nOk++;
          const v = Math.hypot(infos[c].f[0] - activeNow[r].z[0], infos[c].f[1] - activeNow[r].z[1]);
          if (v < best){ sec = best; best = v; } else if (v < sec) sec = v;
        }
        if (nOk){ DIAG.nRow++; if (nOk >= 2) DIAG.nRowMulti++; if (nOk >= 2 && sec - best < 0.5) DIAG.nRowTie++; }
        DIAG.nCell += nOk;
      }
      for (let r = 0; r < nT; r++){
        const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;
        if (!pc) continue;
        const tr = activeNow[r], it = infos[c];
        used[c] = true;
        it.pred = tr.pred;
        it.cor = [tr.pred[0] + COR_BETA * (it.f[0] - tr.pred[0]),
                  tr.pred[1] + COR_BETA * (it.f[1] - tr.pred[1])];
        /* 更新轨迹历史（先存旧的，再覆盖） */
        tr.z2 = tr.z; tr.f2 = tr.last;
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
        const viol = pc.step > MAX_STEP * Math.min(pc.gap, GAP_DIST_CAP) + 0.05 + 1e-9;
        if (viol) nViol++;
        maxStep = Math.max(maxStep, pc.step / pc.gap);
        cur.push([tr.id, it.ix, it.iy, viol, it.p]);
      }
    }
    for (let j = 0; j < infos.length; j++){
      if (used[j]) continue;
      const it = infos[j];
      let link = null;
      if (RELINK && i > 0){
        const dx = Math.min(it.f[0], 6.10 - it.f[0]), dy = Math.min(it.f[1], 13.40 - it.f[1]);
        const edge = (dx < 0 || dy < 0) ? 0 : Math.min(dx, dy);
        const cands = [];
        for (const tr of active){
          if (i - tr.last !== 1) continue;
          const d = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
          if (d <= MAX_STEP + 0.05) continue;
          if (d > 1.20) continue;
          if (edge <= 8.0 / fps) continue;
          cands.push({tr, d});
        }
        if (cands.length === 1) link = cands[0].tr;
      }
      if (link){
        link.z2 = link.z; link.f2 = link.last;
        link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;
        used[j] = true; nRelink++; nViol++;
        it.cor = it.f.slice();
        cur.push([link.id, it.ix, it.iy, true, it.p]);
        continue;
      }
      if (it.score < BIRTH){ nBirthBlocked++; continue; }
      const tr = {id: nextId++, z: it.f, z2: null, f2: null,
                  w: it.w, h: it.h, last: i, box: it.box, pred: it.f};
      active.push(tr);
      it.cor = it.f.slice();
      cur.push([tr.id, it.ix, it.iy, false, it.p]);
    }
    for (let k = active.length - 1; k >= 0; k--){
      if (i - active[k].last > gapLimitFor(active[k], infos)){
        retired.add(active[k].id);
        active.splice(k, 1);
      }
    }
    out.push([t, cur]);
    foot.push([t, maxStep, nViol]);
    /* 把修正脚点挂回检测对象，方便落盘/核对（正式实现里进 dump 的 det 字段） */
    for (const it of infos) if (it.cor) it.p.__cor = it.cor;
  }
  return {tracks: out, foot, nRelink, nIds: nextId - 1, nRetired: retired.size,
          nDedup, nNoTorso, nBirthBlocked, diag: DIAG};
}

/* 匈牙利（同 index.html，原样） */
function hungarian(cost){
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

module.exports = {torsoOf, skelSame, dedupFrame, footOf, trackRows2, hungarian,
                  FOOT_TORSO_K, CMIN, ANK_MIN};
