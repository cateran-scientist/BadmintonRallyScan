const fs = require('fs');
const M = require('./_t_track_extract.js');
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const rows = D.people['ylp640_320'];
const want = [12.200, 12.233];
for (const row of rows){
  if (!want.some(t => Math.abs(row[0] - t) < 1e-6)) continue;
  console.log('t =', row[0].toFixed(3));
  for (const p of (row[1] || [])){
    const b = p.bbox, kp = p.kpts || [];
    const ft = M.footPtOf(p);
    if (!ft) continue;
    if (Math.abs(ft[0] * 640 - 460) > 12 || Math.abs(ft[1] * 360 - 234) > 8) continue;
    const a15 = kp[15], a16 = kp[16];
    const a = (a15 && a16) ? Math.abs(a15[1] - a16[1]) / 2 : 0;
    console.log('  框底y=%.2f 踝15y=%.2f 踝16y=%.2f a=%.2f 脚点=(%.2f,%.2f) 框宽=%.2f',
      b[3] * 360, a15 ? a15[1] * 360 : NaN, a16 ? a16[1] * 360 : NaN,
      a * 360, ft[0] * 640, ft[1] * 360, (b[2] - b[0]) * 640);
  }
}
