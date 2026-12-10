/* 验证「无修正」脚点叠加是否应与原始倒三角完全重合。
   用 index.html 的**原函数**（courtZones / homographyFromCourt / inv3 / applyH /
   courtTrackerHi / fixCam / footPtOf），真实标定 + 真实姿态数据。 */
const fs = require('fs');
const path = require('path');
const ROOT = 'P:/tracknet';
const src = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8').split('\n');
const NAMES = ['lineLen', 'lineByType', 'lineEq', 'courtIntersect', 'borderLine', 'courtZones',
               'solveLinear', 'homographyFromPairs', 'homographyFromCourt', 'netPlaneCorners',
               'homographyFromNetPlane', 'cameraFromPlanes', 'inv3', 'applyH', 'solve3',
               'fixCam', 'courtTrackerHi', 'footPtOf'];
function grab(name){
  const start = src.findIndex(ln => ln.startsWith('function ' + name + '('));
  if (start < 0) return null;
  let depth = 0; const out = [];
  for (let i = start; i < src.length; i++){
    out.push(src[i]);
    depth += (src[i].match(/\{/g) || []).length - (src[i].match(/\}/g) || []).length;
    if (depth === 0 && i > start) return out.join('\n');
  }
  return null;
}
const parts = [];
for (const n of NAMES){ const g = grab(n); if (!g){ console.log('缺函数', n); process.exit(1);} parts.push(g); }
parts.push('const COURT_W = 6.10, COURT_L = 13.40;');
parts.push('let courtData = null; function setCourt(d){ courtData = d; }');
parts.push('module.exports = {courtZones, homographyFromCourt, inv3, applyH, fixCam, courtTrackerHi, footPtOf, setCourt};');
fs.writeFileSync(path.join(ROOT, '_t_ovl_extract.js'), parts.join('\n\n'), 'utf8');
const T = require(path.join(ROOT, '_t_ovl_extract.js'));

const st = JSON.parse(fs.readFileSync(path.join(ROOT, 'app_state.json'), 'utf8'));
const KEY = Object.keys(st).find(k => k.indexOf('annot.mp4') >= 0);
T.setCourt(st[KEY].court);
console.log('标定线类别:', [...new Set(st[KEY].court.lines.map(l => l.type))].join(', '));

const Hg = T.homographyFromCourt(T.courtZones());
const Hi = T.courtTrackerHi();
const cam = T.fixCam();
console.log('Hg', Hg ? '有' : '无', ' Hi', Hi ? '有' : '无', ' fixCam', cam ? '有' : '无');
if (!Hg || !Hi || !cam){ console.log('标定不完整'); process.exit(1); }
console.log('cam.Hg 与 Hg 是否同一矩阵:',
  JSON.stringify(cam.Hg) === JSON.stringify(Hg));

/* 1) Hi 是否真的是 Hg 的逆（按尺度归一后逐元素比） */
const Hinv = T.inv3(Hg);
const sc = a => { const m = Math.max(...a.flat().map(Math.abs)); return a.flat().map(v => v / m); };
const a = sc(Hi), b = sc(Hinv);
let dmax = 0;
for (let i = 0; i < 9; i++) dmax = Math.max(dmax, Math.abs(a[i] - b[i]));
console.log('Hi 与 inv3(Hg) 最大差（归一后）:', dmax.toExponential(3));

/* 2) 真实检测：脚点 → 地面 → 再投回图像，看是否回到原地 */
const VAR = process.argv[2] || 'ylp640_320';
const d = JSON.parse(fs.readFileSync(path.join(ROOT, 'pose_exp_results.json'), 'utf8'));
const rows = d.people[VAR];
console.log('变体', VAR, '帧', rows.length, ' 行格式', JSON.stringify(rows[0][0]), typeof rows[0][1]);
let n = 0, worst = 0, sumPx = 0;
const VW = 1920, VH = 1080;
for (let i = 0; i < rows.length; i += 37){
  for (const p of (rows[i][1] || [])){
    const bb = p.bbox || p.slice(0, 4);
    if (!bb || bb.length < 4) continue;
    const ft = T.footPtOf(p) || [(bb[0] + bb[2]) / 2, bb[3]];
    const g = T.applyH(Hi, ft[0], ft[1]);
    if (!g || !isFinite(g[0]) || !isFinite(g[1])) continue;
    const back = T.applyH(Hg, g[0], g[1]);
    const dx = (back[0] - ft[0]) * VW, dy = (back[1] - ft[1]) * VH;
    const e = Math.hypot(dx, dy);
    worst = Math.max(worst, e); sumPx += e; n++;
  }
}
console.log('往返样本', n, ' 平均误差', (sumPx / n).toFixed(6), 'px  最大', worst.toFixed(6), 'px');

/* 3) 反过来：地面点用 cam.Hg 投回图像，与 Hg 比较 */
let d2 = 0;
for (const [X, Y] of [[0, 0], [6.1, 0], [3, 6.7], [1, 13.4], [5, 11]]){
  const p1 = T.applyH(Hg, X, Y), p2 = T.applyH(cam.Hg, X, Y);
  d2 = Math.max(d2, Math.hypot((p1[0] - p2[0]) * VW, (p1[1] - p2[1]) * VH));
}
console.log('cam.Hg 与 Hg 投影最大差:', d2.toFixed(6), 'px');

/* 4) 脚点本身：footPtOf 返回的是归一化还是像素？ */
const p0 = (rows[0][1] || [])[0];
if (p0){
  const ft = T.footPtOf(p0);
  console.log('样例 bbox', JSON.stringify((p0.bbox || p0.slice(0, 4)).map(v => +v.toFixed(4))),
              ' footPtOf', JSON.stringify(ft && ft.map(v => +v.toFixed(4))));
}
