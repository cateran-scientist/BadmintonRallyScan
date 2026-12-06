// 只读诊断：+YLP320 在 11.8 s 的 #3 → #8 换号，逐帧打印追踪决策链。
// 逻辑与 _t_track_extract.js（从 index.html 原样抽取）逐行同口径，只加插桩。
const fs = require('fs');
const M = require('./_t_track_extract.js');
const {kfNew, kfPredict, kfInnovate, kfUpdate, hungarian, boxContRatio} = M;

const VAR = process.argv[2] || 'ylp640_320';
const T0 = +(process.argv[3] || 11.3), T1 = +(process.argv[4] || 12.4);

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people[VAR];

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = M.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const ix = ft[0], iy = ft[1];
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy,
          box: [b[0], b[1], b[2], b[3]]};
};

const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;
const OCC_CONT = 0.20;
const active = [];
let nextId = 1;

const gapLimitFor = (tr, infos) => {
  const lb = tr.box;
  if (lb && infos){
    for (const it of infos){
      if (it.box && boxContRatio(lb, it.box) >= OCC_CONT) return MAX_GAP_OCC;
    }
  }
  return MAX_GAP;
};
const px = v => (v * 640).toFixed(1);
const pxY = v => (v * 360).toFixed(1);

for (let i = 0; i < rows.length; i++){
  const t = rows[i][0], boxes = rows[i][1] || [];
  const infos = [];
  for (const p of boxes){
    const m = measure(p);
    if (!m) continue;
    infos.push({p, f: m.f, w: m.w, h: m.h, ix: m.ix, iy: m.iy, box: m.box});
  }
  for (const tr of active) kfPredict(tr.kf);
  const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));
  const used = new Array(infos.length).fill(false);
  const cur = [];
  const log = t >= T0 && t <= T1;

  if (log){
    console.log(`\n=== t=${t.toFixed(3)} 帧${i} 检测${infos.length}个 活跃轨迹${active.length}个(可用${activeNow.length}) ===`);
    infos.forEach((it, j) => {
      console.log(`  D${j} 框[${px(it.box[0])},${pxY(it.box[1])},${px(it.box[2])},${pxY(it.box[3])}] ` +
        `w=${it.w.toFixed(1)} h=${it.h.toFixed(1)} 脚点px=(${px(it.ix)},${pxY(it.iy)}) ` +
        `f=(${it.f[0].toFixed(2)},${it.f[1].toFixed(2)}) score=${(it.p.score ?? 0).toFixed(2)}`);
    });
    for (const tr of active){
      const gl = gapLimitFor(tr, infos);
      console.log(`  T#${tr.id} last=${tr.last}(gap ${i - tr.last}) 上限=${gl} ` +
        `z=(${tr.z[0].toFixed(2)},${tr.z[1].toFixed(2)}) 预测=(${tr.kf.p[0].toFixed(2)},${tr.kf.p[1].toFixed(2)}) ` +
        `w=${tr.w.toFixed(1)} h=${tr.h.toFixed(1)} ${activeNow.includes(tr) ? '' : '【已过期】'}`);
    }
  }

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
          const gate = MAX_STEP * gl + 0.05;
          if (log){
            const sw = ((it.w + 1) / (tr.w + 1)).toFixed(2), sh = ((it.h + 1) / (tr.h + 1)).toFixed(2);
            console.log(`    配对 #${tr.id}×D${c}: step=${step.toFixed(3)} 门限=${gate.toFixed(3)} ` +
              `${step > gate ? '★超门' : '入门'} 尺寸比 w=${sw} h=${sh} ${sizeOk ? 'OK' : '★尺寸拒'}` +
              `${step <= gate && sizeOk ? ' → cost=' + (Math.sqrt(kfInnovate(tr.kf, it.f)[2]) + 0.2 * step).toFixed(2) : ''}`);
          }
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
    if (log) console.log('    匈牙利分配: ' + activeNow.map((tr, r) => `#${tr.id}→D${asg[r]}`).join(' '));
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
    if (log) console.log(`    ★ 新建 #${tr.id} ← D${j}`);
  }
  for (let k = active.length - 1; k >= 0; k--){
    if (i - active[k].last > gapLimitFor(active[k], infos)){
      if (log) console.log(`    ☠ 删除 #${active[k].id}（gap ${i - active[k].last}）`);
      active.splice(k, 1);
    }
  }
  if (log) console.log('    本帧输出: ' + cur.map(x => `#${x[0]}${x[3] ? '(超限)' : ''}`).join(' '));
}
