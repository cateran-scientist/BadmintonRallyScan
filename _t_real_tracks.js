// 只读：按 index.html 的口径（courtZones + homographyFromCourt + inv3 + trackRows）
// 复刻页面上的脚点追踪，导出带追踪号的检测，供 _t_real_seg.py 分析。
// 追踪函数本身来自 _t_track_extract.js（由 _t_extract_js.py 从 index.html 原样抽出）。
const fs = require('fs');
const path = require('path');
const T = require('./_t_track_extract.js');

const ROOT = 'P:/tracknet';
const VAR = process.argv[2] || 'ylp640_320';

const st = JSON.parse(fs.readFileSync(path.join(ROOT, 'app_state.json'), 'utf8'));
const KEY = Object.keys(st).find(k => k.indexOf('annot.mp4') >= 0);
const courtData = st[KEY].court;

const COURT_W = 6.10, COURT_L = 13.40;

function lineLen(l){
  return Math.hypot(l.p2[0] - l.p1[0], l.p2[1] - l.p1[1]);
}
function lineByType(type){
  let best = null, bl = -1;
  for (const l of courtData.lines){
    if (l.type !== type) continue;
    const ln = lineLen(l);
    if (ln > bl){ bl = ln; best = l; }
  }
  return best;
}
function lineEq(l){
  const [x1, y1] = l.p1, [x2, y2] = l.p2;
  return [y2 - y1, x1 - x2, x2 * y1 - x1 * y2];
}
function courtIntersect(a, b){
  const [a1, b1, c1] = lineEq(a), [a2, b2, c2] = lineEq(b);
  const det = a1 * b2 - a2 * b1;
  if (Math.abs(det) < 1e-9) return null;
  return [(b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det];
}
function courtZones(){
  const L = lineByType('left'), R = lineByType('right'), N = lineByType('net');
  if (!L || !R || !N) return null;
  const nBL = courtIntersect(lineByType('near'), L), nBR = courtIntersect(lineByType('near'), R);
  const fBL = courtIntersect(lineByType('far'), L), fBR = courtIntersect(lineByType('far'), R);
  if (!nBL || !nBR || !fBL || !fBR) return null;
  return {court: [nBL, nBR, fBR, fBL]};
}
function solveLinear(A, b){
  const n = b.length;
  for (let i = 0; i < n; i++){
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r;
    if (Math.abs(A[p][i]) < 1e-12) return null;
    [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
    const d = A[i][i];
    for (let c = i; c < n; c++) A[i][c] /= d;
    b[i] /= d;
    for (let r = 0; r < n; r++){
      if (r === i) continue;
      const f = A[r][i];
      if (!f) continue;
      for (let c = i; c < n; c++) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  return b;
}
function homographyFromPairs(src, dst){
  const A = [], b = [];
  for (let i = 0; i < 4; i++){
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]); b.push(v);
  }
  const h = solveLinear(A, b);
  return h ? [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]] : null;
}
function inv3(H){
  const a = H[0][0], b = H[0][1], c = H[0][2], d = H[1][0], e = H[1][1],
        f = H[1][2], g = H[2][0], h = H[2][1], i = H[2][2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const id = 1 / det;
  return [[A * id, -(b * i - c * h) * id, (b * f - c * e) * id],
          [B * id, (a * i - c * g) * id, -(a * f - c * d) * id],
          [C * id, -(a * h - b * g) * id, (a * e - b * d) * id]];
}
function applyH(H, x, y){
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
}

const z = courtZones();
if (!z) throw new Error('courtZones 失败');
const Hg = homographyFromPairs([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]], z.court);
const Hi = inv3(Hg);

const d = JSON.parse(fs.readFileSync(path.join(ROOT, 'pose_exp_results.json'), 'utf8'));
const rows = d.people[VAR];
if (!rows) throw new Error('没有变体 ' + VAR + '，可选：' + Object.keys(d.people).join(','));

const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = T.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const ix = ft[0], iy = ft[1];
  const q = applyH(Hi, ix, iy);
  if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy,
          box: [b[0], b[1], b[2], b[3]]};
};

const r = T.trackRows(rows, measure);

// 导出：[t, [[id, ix, iy, viol, bbox, kpts], ...]]
const out = [];
let nDet = 0;
for (const [t, cur] of r.tracks){
  const row = [];
  for (const e of cur){
    const p = e[4];
    row.push({id: e[0], ix: e[1], iy: e[2], viol: e[3],
              bbox: p.bbox, kpts: p.kpts, score: p.score});
    nDet++;
  }
  out.push({t, dets: row});
}
const dst = path.join(ROOT, '_t_real_tracks_' + VAR + '.json');
fs.writeFileSync(dst, JSON.stringify({variant: VAR, rows: out}));
console.log('变体 ' + VAR + '：' + out.length + ' 帧，' + nDet + ' 个带号检测 → ' + dst);
const ids = new Set();
for (const row of out) for (const e of row.dets) ids.add(e.id);
console.log('追踪号总数 ' + ids.size + '（最大 #' + Math.max(...ids) + '）');
