// 噪声地板：同一人相邻两帧、框几乎没动时的地面脚点位移（按远近分区），用来判断 0.45 m 硬门是否高于噪声
const fs = require('fs');
const {footPtOf} = require('./_t_track_extract.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const g = (ix, iy) => { const q = applyH(HI.Hg, ix * 640, iy * 360); return [q[0] * HI.SC[0], q[1] * HI.SC[1]]; };
const q = (a, p) => { const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };

for (const key of ['ylp640', 'ylp640_320']) {
  const rows = D.people[key];
  const buckets = {near: [], mid: [], far: []};
  const n = {near: 0, mid: 0, far: 0};
  for (let i = 1; i < rows.length; i++) {
    const A = rows[i - 1][1] || [], B = rows[i][1] || [];
    for (const pb of B) {
      // 找上一帧同一个人的框：IoU 最大且中心位移 <1.5px
      let best = null;
      for (const pa of A) {
        const a = pa.bbox, b = pb.bbox;
        const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
        const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
        if (w <= 0 || h <= 0) continue;
        const inter = w * h;
        const ar = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
        const iou = inter / ar;
        const dc = Math.hypot((a[0] + a[2] - b[0] - b[2]) / 2 * 640, (a[1] + a[3] - b[1] - b[3]) / 2 * 360);
        if (dc > 1.5) continue;
        if (!best || iou > best.iou) best = {pa, iou, dc};
      }
      if (!best || best.iou < 0.3) continue;
      const fa = footPtOf(best.pa), fb = footPtOf(pb);
      const ga = g(fa[0], fa[1]), gb = g(fb[0], fb[1]);
      const d = Math.hypot(gb[0] - ga[0], gb[1] - ga[1]);
      const y = (gb[1] + ga[1]) / 2;
      const k = y < 6 ? 'near' : (y < 9 ? 'mid' : 'far');
      buckets[k].push(d); n[k]++;
    }
  }
  console.log(`\n== ${key}（框中心位移<1.5px 的静止样本）`);
  for (const k of ['near', 'mid', 'far']) {
    const a = buckets[k];
    if (!a.length) continue;
    const over = a.filter(v => v > 0.45).length;
    console.log(`  ${k.padEnd(4)} 地面y ${k === 'near' ? '<6m ' : k === 'mid' ? '6~9m' : '>9m '} n=${String(a.length).padStart(5)}  ` +
      `p50=${q(a, 0.5).toFixed(3)} p90=${q(a, 0.9).toFixed(3)} p95=${q(a, 0.95).toFixed(3)} p99=${q(a, 0.99).toFixed(3)} max=${Math.max(...a).toFixed(3)}  ` +
      `>0.45m 占 ${(over / a.length * 100).toFixed(2)}%`);
  }
}
