// 精确归因：每个「新建 ID」当时最近的活跃轨迹差多少（用带诊断的 trackRowsP）
const fs = require('fs');
const {footPtOf} = require('./_t_track_extract.js');
const {trackRowsP} = require('./_t_track_exp.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people.ylp640;
const applyH = (H, x, y) => { const d = H[2][0] * x + H[2][1] * y + H[2][2]; if (!d) return null; return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d]; };
const measure = p => {
  const b = p.bbox; if (!b || b.length < 4) return null;
  const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q0 = applyH(HI.Hg, ft[0] * 640, ft[1] * 360); if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], box: [b[0], b[1], b[2], b[3]]};
};
const gateOf = gap => 0.40 * Math.min(gap, 8) + 0.05;

for (const [name, opt] of [['原样', {}], ['断1帧0.85', {GATE_GAP1: 0.85}], ['图像救援6px', {IMG_RESCUE_PX: 6}]]) {
  const r = trackRowsP(rows, measure, opt);
  const born = r.events.filter(e => e.kind === 'born');
  const cls = {gate: [], lost: [], gapout: [], far: [], dup: []};
  for (const b of born) {
    const n = b.near;
    if (!n) { cls.far.push(b); continue; }
    if (n.gap <= 0) { cls.dup.push(b); continue; }
    if (!n.inNow) { cls.gapout.push(b); continue; }
    const g = gateOf(Math.max(1, n.gap));
    if (n.d > g) cls.gate.push({...b, gate: g});
    else cls.lost.push({...b, gate: g});
  }
  const life = new Map();
  r.tracks.forEach(tr => { for (const c of tr[1]) life.set(c[0], (life.get(c[0]) || 0) + 1); });
  const lens = [...life.values()].sort((a, b) => b - a);
  console.log(`\n[${name}] ID ${life.size}  ≤5帧 ${lens.filter(v => v <= 5).length}  最长 ${lens[0]}  新建 ${born.length} 个`);
  console.log(`   ① 被硬门挡掉（同一位置的轨迹仍在活跃期）: ${cls.gate.length}`);
  console.log(`   ② 门内却没配上（匈牙利输给别的检测 / 尺寸比不符）: ${cls.lost.length}`);
  console.log(`   ③ 断太久已被上限剔除: ${cls.gapout.length}`);
  console.log(`   ④ 附近根本没有轨迹（真新/远处冒出来）: ${cls.far.length}`);
  console.log(`   ⑤ 同帧里就在另一条轨迹旁边（重复框/并排两人）: ${cls.dup.length}`);
  const bins = [[0.45, 0.6], [0.6, 0.85], [0.85, 1.2], [1.2, 99]];
  console.log('   ①按超出量分档：' + bins.map(([a, b]) =>
    `${a}~${b === 99 ? '∞' : b}m ${cls.gate.filter(e => e.near.d > a && e.near.d <= b).length}`).join('  '));
  console.log('   ①里断 1 帧的：' + cls.gate.filter(e => e.near.gap <= 1).length +
              '，断 2~3 帧：' + cls.gate.filter(e => e.near.gap > 1 && e.near.gap <= 3).length +
              '，断 >3 帧：' + cls.gate.filter(e => e.near.gap > 3).length);
  console.log('   ①头 6 个：' + cls.gate.slice(0, 6).map(e => `f${e.i} #${e.near.id}→#${e.id}(${e.near.d.toFixed(2)}>门${e.gate.toFixed(2)},断${e.near.gap})`).join('  '));
}
