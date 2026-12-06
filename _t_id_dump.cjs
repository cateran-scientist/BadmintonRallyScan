// 诊断：0~1.4 s 的检测与追踪号（原样 trackRows），并复原 #4 消亡、#5 新建的决策链
const fs = require('fs');
const {trackRows, footPtOf, boxContRatio} = require('./_t_track_extract.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const measure = p => {
  const b = p.bbox;
  if (!b || b.length < 4) return null;
  const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const ix = ft[0], iy = ft[1];
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy,
          box: [b[0], b[1], b[2], b[3]]};
};

const key = process.argv[2] || 'ylp640';
const rows = D.people[key];
const r = trackRows(rows, measure);
const tracks = r.tracks;

// 全片 ID 统计（确认与原版一致）
const life = new Map();
for (const [, cur] of tracks) for (const row of cur) life.set(row[0], (life.get(row[0]) || 0) + 1);
const lens = [...life.values()].sort((a, b) => b - a);
console.log(`[${key}] 帧 ${tracks.length}  ID 总数 ${life.size}  ≤5帧 ${lens.filter(v => v <= 5).length}  最长 ${lens[0]}`);

const T0 = 0, T1 = 1.4;
const idxs = [];
for (let i = 0; i < tracks.length; i++) if (tracks[i][0] >= T0 && tracks[i][0] <= T1) idxs.push(i);

console.log('\n=== 逐帧：检测框 / 脚点 / 分到的号 ===');
const prevIds = new Set();
for (const i of idxs) {
  const t = tracks[i][0], cur = tracks[i][1];
  const boxes = rows[i][1] || [];
  const ids = cur.map(c => c[0]);
  const born = ids.filter(x => !prevIds.has(x));
  console.log(`\nf${i} t=${t.toFixed(3)} 检测${boxes.length} 号[${ids.join(',')}]${born.length ? ' 新建[' + born.join(',') + ']' : ''}`);
  // 按 id 反查检测
  for (const c of cur) {
    const m = measure(c[4]);
    const b = c[4].bbox;
    const ft = footPtOf(c[4]);
    console.log(`   #${String(c[0]).padStart(3)} score=${c[4].score.toFixed(2)} box=[${b.map(v => v.toFixed(3)).join(',')}] ` +
                `框px=(${Math.round((b[2] - b[0]) * 640)})x${((b[3] - b[1]) * 360).toFixed(0)} ` +
                `脚点px=(${(ft[0] * 640).toFixed(1)},${(ft[1] * 360).toFixed(1)}) 地面=(${m ? m.f.map(v => v.toFixed(2)).join(',') : '--'})`);
  }
  prevIds.clear(); for (const x of ids) prevIds.add(x);
}

// ---- 每帧各活跃轨迹的匹配代价（复刻 trackRows 的诊断视角）----
console.log('\n=== 0.40~0.85 s：#4/#5 与检测的匹配明细 ===');
const MAX_STEP = 0.40, MAX_GAP = 8, MAX_GAP_OCC = 30;
// 用输出倒推轨迹状态
const lastSeen = new Map();   // id -> {i, f, w, h, box}
const hist = [];
for (let i = 0; i < tracks.length && tracks[i][0] <= 1.0; i++) {
  const boxes = (rows[i][1] || []).map(measure).filter(Boolean);
  const cur = tracks[i][1];
  hist.push({i, t: tracks[i][0], boxes, cur});
}
for (const h of hist) {
  if (h.t < 0.40) { for (const c of h.cur) lastSeen.set(c[0], {i: h.i, f: measure(c[4]).f, w: measure(c[4]).w, h: measure(c[4]).h, box: c[4].bbox}); continue; }
  const idsNow = new Set(h.cur.map(c => c[0]));
  console.log(`\nf${h.i} t=${h.t.toFixed(3)}`);
  for (const [id, st] of lastSeen) {
    if (id !== 4 && id !== 5) continue;
    const gap = h.i - st.i;
    let occ = false;
    for (const b of h.boxes) if (boxContRatio(st.box, b.box) >= 0.20) occ = true;
    console.log(`   #${id} 最后出现 f${st.i} (断 ${gap} 帧) 上限=${occ ? MAX_GAP_OCC : MAX_GAP} ` +
                `近框被占=${occ}  本帧在场上=${idsNow.has(id)}`);
    for (const b of h.boxes) {
      const step = Math.hypot(b.f[0] - st.f[0], b.f[1] - st.f[1]);
      const gl = Math.min(gap, MAX_GAP);
      const gate = MAX_STEP * gl + 0.05;
      const sizeOk = 0.5 <= (b.w + 1) / (st.w + 1) <= 2.0 && 0.5 <= (b.h + 1) / (st.h + 1) <= 2.0;
      console.log(`        → 检测 脚点(${b.f.map(v => v.toFixed(2)).join(',')}) step=${step.toFixed(3)}m 门=${gate.toFixed(3)}m ` +
                  `${step > gate ? '超门' : '过门'} 尺寸比=${((b.w + 1) / (st.w + 1)).toFixed(2)}/x` +
                  `${((b.h + 1) / (st.h + 1)).toFixed(2)} ${sizeOk ? 'OK' : '尺寸不符'}`);
    }
  }
  for (const c of h.cur) lastSeen.set(c[0], {i: h.i, f: measure(c[4]).f, w: measure(c[4]).w, h: measure(c[4]).h, box: c[4].bbox});
  // 清理：从未再出现的（仅用于诊断）
}
