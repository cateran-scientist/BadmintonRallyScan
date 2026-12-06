/* 在生产输入（ground 扁平行）上做两件事：
   1) 0:00.4~0:01.0 那个人的脚点逐帧步长（地面米 + 原片像素）
   2) 新建 ID 归因：拿 trackRows 的真实结果，看每个新号的前一帧是不是「同一个框」 */
const fs = require('fs');
const { footPtOf, trackRows } = require('./_t_track_extract.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const G = JSON.parse(fs.readFileSync('sig/ground_f1cccc0ae621e979.json', 'utf8'));

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const M = p => {
  if (!p || p.length < 5) return null;
  const ft = footPtOf(p) || [(p[0] + p[2]) / 2, p[3]];
  const q0 = applyH(HI.Hg, ft[0] * 640, ft[1] * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return { f: q, w: (p[2] - p[0]) * 640, h: (p[3] - p[1]) * 360, ix: ft[0], iy: ft[1],
           box: [p[0], p[1], p[2], p[3]] };
};

// ---------- 1) 逐个帧看那个人的脚点 ----------
console.log('== 0:00.40~0:01.00 脚点（脚点像素为 640×360 口径）');
let prev = null;
for (let i = 12; i <= 30; i++) {
  const t = G.people[i][0];
  let best = null, bd = 1e9;
  for (const p of G.people[i][1]) {
    const m = M(p); if (!m) continue;
    const d = Math.hypot(m.ix * 640 - 400, m.iy * 360 - 248);
    if (d < bd) { bd = d; best = { m, p }; }
  }
  if (!best) { console.log(`f${i} t=${t.toFixed(3)} 无`); continue; }
  const { m, p } = best;
  let s = '';
  if (prev) {
    const dpx = Math.hypot((m.ix - prev.ix) * 640, (m.iy - prev.iy) * 360);
    const dm = Math.hypot(m.f[0] - prev.f[0], m.f[1] - prev.f[1]);
    s = `Δ原片 ${dpx.toFixed(1)} px  Δ地面 ${dm.toFixed(2)} m`;
  }
  console.log(`f${i} t=${t.toFixed(3)} 脚点(${m.ix.toFixed(1)},${m.iy.toFixed(1)}) 框底y=${(p[3] * 360).toFixed(1)}  ${s}`);
  prev = m;
}

// ---------- 2) 新建 ID 归因 ----------
const r = trackRows(G.people, M);
const firstSeen = new Map();   // id -> 首帧
r.tracks.forEach((tr, i) => {
  for (const c of tr[1]) if (!firstSeen.has(c[0])) firstSeen.set(c[0], i);
});
const kinds = { gate: 0, dup: 0, fresh: 0, noPrev: 0 };
const gateList = [];
for (const [id, i] of firstSeen) {
  if (i === 0) { kinds.fresh++; continue; }
  const cur = (r.tracks[i][1] || []).find(c => c[0] === id);
  if (!cur) continue;
  const prevDets = G.people[i - 1][1].map(p => M(p)).filter(Boolean);
  if (!prevDets.length) { kinds.noPrev++; continue; }
  let near = null, nd = 1e9;
  for (const q of prevDets) {
    const dist = Math.hypot((cur[1] - q.ix) * 640, (cur[2] - q.iy) * 360);
    if (dist < nd) { nd = dist; near = q; }
  }
  if (!near || nd > 13) { kinds.fresh++; continue; }     // 原片 13 px 内没有上一帧的框 = 真新
  const prevIds = (r.tracks[i - 1][1] || []).map(c => c[0]);
  const owner = (r.tracks[i - 1][1] || []).find(c =>
    Math.hypot((c[1] - near.ix) * 640, (c[2] - near.iy) * 360) < 13);
  const usedByOther = owner ? true : false;
  const dm = Math.hypot(cur[3] != null ? 0 : 0, 0);  // 占位，真实值下面算
  const q0 = applyH(HI.Hg, near.ix * 640, near.iy * 360);
  const qn = q0 ? [q0[0] * HI.SC[0], q0[1] * HI.SC[1]] : null;
  const cf = applyH(HI.Hg, cur[1] * 640, cur[2] * 360);
  const cg = cf ? [cf[0] * HI.SC[0], cf[1] * HI.SC[1]] : null;
  const dm2 = qn && cg ? Math.hypot(cg[0] - qn[0], cg[1] - qn[1]) : 0;
  if (usedByOther && dm2 > 0.45) { kinds.gate++; gateList.push({ id, i, dpx: nd, dm: dm2 }); }
  else if (usedByOther) kinds.dup++;
  else kinds.fresh++;
}
console.log('\n== 新建 ID 归因（相邻帧 13 原片像素内是否有旧框）');
console.log(`  旧框被别的号占着、地面距离又超 0.45 m → 门限误杀：${kinds.gate}`);
console.log(`  旧框被别的号占着、地面上其实够得着（配对算法丢了）：${kinds.dup}`);
console.log(`  上一帧那个位置根本没人（真新/远处进场）：${kinds.fresh}`);
console.log(`  上一帧整帧没人：${kinds.noPrev}`);
console.log(`  合计 ${firstSeen.size} 个 ID`);
if (gateList.length) {
  const s = gateList.map(b => b.dpx).sort((a, b) => a - b);
  console.log(`  误杀时图像位移：中位 ${s[s.length >> 1].toFixed(1)} px，p90 ${s[Math.floor(s.length * 0.9)].toFixed(1)} px，最大 ${s[s.length - 1].toFixed(1)} px（原片）`);
}
