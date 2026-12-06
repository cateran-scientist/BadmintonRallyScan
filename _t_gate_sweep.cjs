// 参数扫描：只看指标，不改生产代码。基准必须复现 118 ID / 最长 2711 帧。
const fs = require('fs');
const {footPtOf, trackRows} = require('./_t_track_extract.js');
const {trackRowsP} = require('./_t_track_exp.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people.ylp640;
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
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
  // 单应在该点的局部尺度：图像 1 px 折算多少米（取 x/y 两个方向较大者）
  const qx = applyH(HI.Hg, ix * 640 + 1, iy * 360), qy = applyH(HI.Hg, ix * 640, iy * 360 + 1);
  let scale = 0;
  if (qx && qy) scale = Math.max(Math.hypot((qx[0] - q0[0]) * HI.SC[0], (qx[1] - q0[1]) * HI.SC[1]),
                                 Math.hypot((qy[0] - q0[0]) * HI.SC[0], (qy[1] - q0[1]) * HI.SC[1]));
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy, scale, box: [b[0], b[1], b[2], b[3]]};
};
const meas = rows.map(r => (r[1] || []).map(measure));

function metrics(res) {
  const life = new Map(), segs = new Map();  // 每个 id 的观测帧集合（找断帧重连）
  for (let i = 0; i < res.tracks.length; i++) {
    for (const row of res.tracks[i][1]) {
      life.set(row[0], (life.get(row[0]) || 0) + 1);
      if (!segs.has(row[0])) segs.set(row[0], []);
      segs.get(row[0]).push(i);
    }
  }
  const lens = [...life.values()].sort((a, b) => b - a);
  // 可疑重连：同一 id 相邻两次观测间隔 >=2 帧，折算速度 >6 m/s
  let reconn = 0, susp = 0;
  for (const [id, fr] of segs) {
    for (let k = 1; k < fr.length; k++) {
      const gap = fr[k] - fr[k - 1];
      if (gap < 2) continue;
      reconn++;
      const a = res.tracks[fr[k - 1]][1].find(r => r[0] === id);
      const b = res.tracks[fr[k]][1].find(r => r[0] === id);
      const mA = measure(a[4]), mB = measure(b[4]);
      if (!mA || !mB) continue;
      const v = Math.hypot(mB.f[0] - mA.f[0], mB.f[1] - mA.f[1]) / (gap / 30);
      if (v > 6) susp++;
    }
  }
  return {ids: life.size, short: lens.filter(v => v <= 5).length, longest: lens[0], reconn, susp};
}
function idAt(res, t, x, y) {
  for (const [tt, cur] of res.tracks) {
    if (Math.abs(tt - t) > 1e-6) continue;
    let best = null;
    for (const row of cur) {
      const m = measure(row[4]); if (!m) continue;
      const d = Math.hypot(m.f[0] - x, m.f[1] - y);
      if (!best || d < best[0]) best = [d, row[0]];
    }
    return best ? best[1] : null;
  }
  return null;
}

const base = trackRows(rows, measure);
const mb = metrics(base);
console.log(`基准（原样 trackRows）：ID ${mb.ids}  ≤5帧 ${mb.short}  最长 ${mb.longest}  重连 ${mb.reconn} 其中>6m/s ${mb.susp}`);
const c1 = idAt(base, 0.567, 2.26, 8.63), c2 = idAt(base, 0.733, 1.96, 9.01);
console.log(`本案：0:00.57 #${c1} → 0:00.73 #${c2}  ${c1 === c2 ? '接回' : '换号'}`);

const cfgs = [
  ['原样', {}],
  ['断1帧门限 0.60 m', {GATE_GAP1: 0.60}],
  ['断1帧门限 0.85 m', {GATE_GAP1: 0.85}],
  ['断1帧门限 1.00 m', {GATE_GAP1: 1.00}],
  ['图像救援 2px', {IMG_RESCUE_PX: 2}],
  ['图像救援 3px', {IMG_RESCUE_PX: 3}],
  ['图像救援 4px', {IMG_RESCUE_PX: 4}],
  ['图像救援 6px', {IMG_RESCUE_PX: 6}],
  ['步长取min(观测,预测)', {PRED_HYBRID: 1}],
  ['噪声地板 2px', {NOISE_PX: 2}],
  ['噪声地板 3px', {NOISE_PX: 3}],
  ['噪声地板 4px', {NOISE_PX: 4}],
  ['噪声地板 5px', {NOISE_PX: 5}],
  ['min+断1帧0.60', {PRED_HYBRID: 1, GATE_GAP1: 0.60}],
  ['门限用EMA(0.5)', {GATE_EMA: 0.5}],
  ['门限用EMA(0.3)', {GATE_EMA: 0.3}],
];
console.log('\n配置                     ID    ≤5帧  最长  重连  可疑(>6m/s)  1帧>0.45m  本案');
for (const [name, opt] of cfgs) {
  const r = trackRowsP(rows, measure, opt);
  const m = metrics(r);
  const a = idAt(r, 0.567, 2.26, 8.63), b = idAt(r, 0.733, 1.96, 9.01);
  const nres = (r.events || []).filter(e => e.kind === 'rescue').length;
  const nwide = (r.events || []).filter(e => e.kind === 'wide1').length;
  console.log(`${name.padEnd(22)} ${String(m.ids).padStart(4)} ${String(m.short).padStart(5)} ${String(m.longest).padStart(6)} ${String(m.reconn).padStart(5)} ${String(m.susp).padStart(9)} ${String(nwide).padStart(10)}      ` +
              `${a}→${b} ${a === b ? '接回' : '换号'}${opt.IMG_RESCUE_PX ? ` 救援${nres}次` : ''}`);
  if (nwide) {
    const ev = r.events.filter(e => e.kind === 'wide1');
    const safe = ev.filter(e => e.iou >= 0.6 && e.dpx <= 6).length;
    const sus = ev.filter(e => e.iou < 0.3 || e.dpx > 10).length;
    const st = ev.map(e => e.step).sort((x, y) => x - y);
    console.log(`   └ 放宽的 ${nwide} 次：框IoU≥0.6且图像位移≤6px ${safe} 次(${(safe / nwide * 100).toFixed(0)}%)；` +
                `可疑(框IoU<0.3或位移>10px) ${sus} 次；步长中位 ${st[st.length >> 1].toFixed(2)} m，最大 ${st[st.length - 1].toFixed(2)} m`);
  }
}
