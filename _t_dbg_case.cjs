/* 把原样抽取的 trackRows 复制一份并插日志（只改副本，不动 index.html / _t_track_extract.js）。
   用法：node _t_dbg_case.cjs ylp640_320 1690 1725
   打印这些帧里：谁还活着、检测数、匈牙利把哪条轨配到哪个检测、被硬门挡住的原因。 */
const fs = require('fs');

const src = fs.readFileSync('_t_track_extract.js', 'utf8');
const a1 = 'const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));';
const a2 = 'const asg = hungarian(C);';
const a3 = 'const c = asg[r], pc = c >= 0 && c < nD ? pinfo[r][c] : null;';
for (const a of [a1, a2, a3]) if (!src.includes(a)) throw new Error('anchor missing: ' + a);

let dbg = src
  .replace(a1, a1 + `
    if (globalThis.DBG && globalThis.DBG.has(i)) console.log('  帧', i, 'active', activeNow.map(t => '#' + t.id + '(gap ' + (i - t.last) + ')').join(' ') || '(空)', '| 检测', infos.length);`)
  .replace(a2, a2 + `
    if (globalThis.DBG && globalThis.DBG.has(i)) {
      for (let r = 0; r < nT; r++) {
        const row = [];
        for (let c = 0; c < nD; c++) {
          const v = C[r][c];
          row.push('d' + c + '=' + (v >= 1e5 ? (v >= 1e6 ? 'BLOCK' : 'UNMAT') : v.toFixed(3)));
        }
        console.log('     #' + activeNow[r].id + ' 代价 ' + row.join(' '));
      }
    }`)
  .replace(a3, a3 + `
    if (globalThis.DBG && globalThis.DBG.has(i)) console.log('     ⇒ #' + activeNow[r].id + ' 配到 ' + (pc ? ('d' + c) : '无') + (pc ? ' step=' + pc.step.toFixed(2) + ' gap=' + pc.gap : ''));`);

fs.writeFileSync('_t_track_dbg.js', dbg);

globalThis.DBG = new Set();
const M = require('./_t_track_dbg.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const VAR = process.argv[2] || 'ylp640_320';
const f0 = +(process.argv[3] || 0), f1 = +(process.argv[4] || 0);
for (let i = f0; i <= f1; i++) globalThis.DBG.add(i);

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
  return { f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy, box: b.slice(0, 4) };
};

const rows = D.people[VAR];
for (let i = f0; i <= f1; i++) {
  const b = rows[i][1];
  const ms = b.map(measure);
  console.log(`帧 ${i} t=${rows[i][0].toFixed(2)}s 检测 ${b.length}（有效 ${ms.filter(Boolean).length}）`,
    b.map((p, k) => `d${k}${ms[k] ? '' : '(无效)'} 框 ${p.bbox.map(v => v.toFixed(3)).join(',')}`).join(' | '));
}
const r = M.trackRows(rows, measure, true);
console.log(`\n整体：${r.nIds} 号 / 退役 ${r.nRetired} / 重连 ${r.nRelink}`);
