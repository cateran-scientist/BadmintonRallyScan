/* 用「页面里那份代码」离线生成新轨迹，落盘到项目文件夹的 pose/。
   路径全部由参数决定（--project / --video / --hi / --data / --out / --old）：
     node _t_dump_new_tracks.cjs [--project 项目文件] [--video 视频] [--write]
   默认输出 pose_tracks_v<指纹8位>_ylp640_256.json，不再写程序目录。
*/
const fs = require('fs');
const crypto = require('crypto');
const pathMod = require('path');

function arg(name, def) {
  const i = process.argv.indexOf(name);
  return (i >= 0 && process.argv[i + 1]) ? process.argv[i + 1] : def;
}
const PROJECT = arg('--project', 'P:/guoxi/SynologyDrive/Desktop/badminton/annot.tnproj.json');
const PROJ = PROJECT.replace(/\.json$/i, '');
const VIDEO = arg('--video', 'P:/tracknet/annot.mp4');
function fp8(p) {
  const fd = fs.openSync(p, 'r');
  const buf = Buffer.alloc(1 << 20);
  const n = fs.readSync(fd, buf, 0, buf.length, 0);
  fs.closeSync(fd);
  return crypto.createHash('sha1').update(buf.slice(0, n)).digest('hex').slice(0, 8);
}
const F = 30;
const HI_PATH = arg('--hi', 'P:/tracknet/_t_hi.json');
const DATA_PATH = arg('--data', pathMod.join(PROJ, 'exp/pose_exp_results.json'));
const OUT = arg('--out', pathMod.join(PROJ, 'pose/pose_tracks_v' + fp8(VIDEO) + '_ylp640_256.json'));
const HI = JSON.parse(fs.readFileSync(HI_PATH, 'utf8'));
const D = JSON.parse(fs.readFileSync(DATA_PATH, 'utf8'));
const rowsRaw = D.people.ylp640_256;
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const toCourt = (ix, iy) => {
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(isFinite)) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return q;
};
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = PROD.poseFootOf(p, PROD.poseTorso(p));
  const ix = ft.ix, iy = ft.iy;
  const q = toCourt(ix, iy);
  if (!q) return null;
  const qy = toCourt(ix, Math.min(1, iy + 1 / 360));
  const mpp = qy ? Math.hypot(q[0] - qy[0], q[1] - qy[1]) : 0;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy, mpp,
          box: [b[0], b[1], b[2], b[3]]};
};
const R = PROD.trackRows(rowsRaw.map(r => [r[0], r[1]]), measure, true);

const rows = [];
for (const [t, cur] of R.tracks){
  const dets = [];
  for (const e of cur){
    const p = e[4] || {};
    dets.push({id: e[0], ix: +e[1].toFixed(4), iy: +e[2].toFixed(4), viol: !!e[3],
               cx: p.__cor ? +p.__cor[0].toFixed(4) : null,
               cy: p.__cor ? +p.__cor[1].toFixed(4) : null,
               fs: p.__fsrc || '',
               bbox: p.bbox, kpts: p.kpts, score: p.score});
  }
  rows.push({t, dets});
}
const nDet = rows.reduce((s, r) => s + r.dets.length, 0);
const ids = new Set();
for (const r of rows) for (const d of r.dets) ids.add(d.id);
const j = {schema: 1, variant: 'ylp640_256', path: VIDEO.replace(/\//g, '\\'),
           fps: 30, n_frames: rows.length, n_det: nDet, n_ids: ids.size,
           rows, foot: R.foot.map(f => [+f[0].toFixed(3), +f[1].toFixed(4), f[2]]),
           saved: new Date().toISOString().slice(0, 19).replace('T', ' ')};

/* 与旧文件逐框比对，确认「哪些框还在、号变了多少」 */
const OLD_PATH = arg('--old', OUT);
let same = 0, moved = 0, gone = 0;
if (fs.existsSync(OLD_PATH)) {
  const OLD = JSON.parse(fs.readFileSync(OLD_PATH, 'utf8'));
  const key = b => b.map(x => x.toFixed(6)).join(',');
  const oldId = new Map();          /* 帧 → {bbox: id} */
  for (const r of OLD.rows){
    const f = Math.round(r.t * F);
    const m = new Map();
    for (const d of r.dets) m.set(key(d.bbox), d.id);
    oldId.set(f, m);
  }
  for (const r of rows){
    const f = Math.round(r.t * F), m = oldId.get(f) || new Map();
    for (const d of r.dets){
      const k = key(d.bbox);
      if (!m.has(k)) continue;
      if (m.get(k) === d.id) same++; else moved++;
    }
  }
  for (const [f, m] of oldId) {
    const keep = new Set((rows.find(r => Math.round(r.t * F) === f) || {dets: []}).dets.map(d => key(d.bbox)));
    for (const k of m.keys()) if (!keep.has(k)) gone++;
  }
  console.log('与旧文件比：号不变 %d，号变了 %d，被去掉的框 %d', same, moved, gone);
} else {
  console.log('没有可比的旧文件：%s', OLD_PATH);
}
console.log('新轨迹：%d 帧 / %d 检测 / %d 个号', rows.length, nDet, ids.size);
if (process.argv.includes('--write')){
  fs.mkdirSync(pathMod.dirname(OUT), {recursive: true});
  const bak = OUT + '.bak_' + new Date().toISOString().slice(0, 10).replace(/-/g, '');
  if (fs.existsSync(OUT) && !fs.existsSync(bak)) fs.copyFileSync(OUT, bak);
  fs.writeFileSync(OUT, JSON.stringify(j), {encoding: 'utf8'});
  console.log('已写入', OUT, '（备份', bak, '）');
} else {
  console.log('（只算不写；加 --write 才落盘）');
}
