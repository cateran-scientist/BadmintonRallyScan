// 细查 0:00.57~0:00.73 的 #4→#5：逐帧框底 / 脚点 / 关键点，比较新旧脚点两种口径
const fs = require('fs');
const {footPtOf} = require('./_t_track_extract.js');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people.ylp640;
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const g = (ix, iy) => { const q = applyH(HI.Hg, ix * 640, iy * 360); return [q[0] * HI.SC[0], q[1] * HI.SC[1]]; };

console.log('帧  时刻    框y2px  框高px  新脚点y  旧脚点y  地面(新)        地面(旧)        踝15  膝14  踝16  膝13');
let prevNew = null, prevOld = null;
for (let i = 12; i <= 24; i++) {
  const boxes = rows[i][1] || [];
  // 取 x 中心在 0.58~0.64 的那个检测（这个人的框）
  const p = boxes.filter(b => (b.bbox[0] + b.bbox[2]) / 2 > 0.58 && (b.bbox[0] + b.bbox[2]) / 2 < 0.645)
                 .sort((a, b) => b.score - a.score)[0];
  if (!p) { console.log(`${i} ${rows[i][0].toFixed(3)}  —无该人检测—`); continue; }
  const b = p.bbox, kp = p.kpts;
  const fn = footPtOf(p);
  const oldY = b[3], oldX = (() => { let s = 0, n = 0; for (const k of [5, 6, 11, 12]) if (kp[k][2] >= 0.2) { s += kp[k][0]; n++; } return n >= 2 ? s / n : (b[0] + b[2]) / 2; })();
  const gNew = g(fn[0], fn[1]), gOld = g(oldX, oldY);
  const dNew = prevNew ? Math.hypot(gNew[0] - prevNew[0], gNew[1] - prevNew[1]) : NaN;
  const dOld = prevOld ? Math.hypot(gOld[0] - prevOld[0], gOld[1] - prevOld[1]) : NaN;
  console.log(`${String(i).padStart(2)} ${rows[i][0].toFixed(3)} ${(b[3] * 360).toFixed(1).padStart(7)} ` +
    `${((b[3] - b[1]) * 360).toFixed(0).padStart(6)} ${(fn[1] * 360).toFixed(1).padStart(8)} ${(oldY * 360).toFixed(1).padStart(8)}  ` +
    `(${gNew.map(v => v.toFixed(2)).join(',')}) ${dNew ? 'Δ' + dNew.toFixed(3) : '     '}  ` +
    `(${gOld.map(v => v.toFixed(2)).join(',')}) ${dOld ? 'Δ' + dOld.toFixed(3) : '     '}  ` +
    `${(kp[15][1] * 360).toFixed(1)}/${(kp[15][2]).toFixed(2)} ${(kp[14][1] * 360).toFixed(1)} ` +
    `${(kp[16][1] * 360).toFixed(1)}/${(kp[16][2]).toFixed(2)} ${(kp[13][1] * 360).toFixed(1)}  score=${p.score.toFixed(2)}`);
  prevNew = gNew; prevOld = gOld;
}
