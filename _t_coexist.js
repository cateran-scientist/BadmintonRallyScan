/* 查「同帧两条轨道共存」到底存不存在、什么条件下出现。
   追踪号已禁止复用（retired 集合），所以理论上「同一人被切成两条并共存」不该再发生。
   本脚本验证：同帧内两个不同追踪号，图像框重叠度 / 地面距离分布如何。 */
const fs = require('fs');
const path = require('path');
const ROOT = 'P:/tracknet';
const T = require(path.join(ROOT, '_t_fix_extract.js'));

const st = JSON.parse(fs.readFileSync(path.join(ROOT, 'app_state.json'), 'utf8'));
const KEY = Object.keys(st).find(k => k.indexOf('annot.mp4') >= 0);
T.setCourt(st[KEY].court);

const VAR = process.argv[2] || 'ylp640_320';
const d = JSON.parse(fs.readFileSync(path.join(ROOT, 'pose_exp_results.json'), 'utf8'));
const rows = d.people[VAR];
const Hi = T.courtTrackerHi();
const measure = p => {
  const b = p && p.bbox; if (!b || b.length < 4) return null;
  const ft = T.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q = T.applyH(Hi, ft[0], ft[1]);
  if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1],
          box: [b[0], b[1], b[2], b[3]]};
};
const tr = T.trackRows(rows, measure, true);
console.log('变体', VAR, '追踪号', tr.nIds, '已退役', tr.nRetired, '重连', tr.nRelink);

const W = 640, H = 360;
const iou = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
};

/* 统计同帧两两：框 IoU、地面距离 */
const pairs = {};
let nFrame = 0, nPair = 0;
for (let i = 0; i < tr.tracks.length; i++){
  const cur = tr.tracks[i][1] || [];
  if (cur.length < 2) continue;
  nFrame++;
  for (let a = 0; a < cur.length; a++){
    for (let b = a + 1; b < cur.length; b++){
      const ea = cur[a], eb = cur[b];
      const pa = ea[4], pb = eb[4];
      if (!pa || !pb || !pa.bbox || !pb.bbox) continue;
      nPair++;
      const key = Math.min(ea[0], eb[0]) + '/' + Math.max(ea[0], eb[0]);
      const p = pairs[key] = pairs[key] || {n: 0, iou: [], gd: [], t0: Infinity, t1: -Infinity};
      p.n++;
      p.iou.push(iou(pa.bbox, pb.bbox));
      const ga = T.applyH(Hi, ea[1], ea[2]), gb = T.applyH(Hi, eb[1], eb[2]);
      if (ga && gb) p.gd.push(Math.hypot(ga[0] - gb[0], ga[1] - gb[1]));
      const t = tr.tracks[i][0];
      p.t0 = Math.min(p.t0, t); p.t1 = Math.max(p.t1, t);
    }
  }
}
const med = a => { const s = a.slice().sort((x, y) => x - y); return s.length ? s[s.length >> 1] : NaN; };
console.log('\n同帧有 ≥2 个检测的帧', nFrame, ' 两两对（帧次）', nPair, ' 不同号对', Object.keys(pairs).length);

const arr = Object.entries(pairs).map(([k, p]) => ({
  k, n: p.n, iou: med(p.iou), gd: med(p.gd), dur: p.t1 - p.t0, t0: p.t0, t1: p.t1
}));
arr.sort((x, y) => y.iou - x.iou);
console.log('\n=== 框重叠度最高的 15 对（IoU 中位）===');
console.log('对'.padEnd(10) + '共存帧'.padStart(8) + '时长s'.padStart(8) +
  'IoU中位'.padStart(10) + '地面距离m'.padStart(11) + '  时间段');
const fmt = t => Math.floor(t / 60) + ':' + (t - 60 * Math.floor(t / 60)).toFixed(2).padStart(5, '0');
for (const r of arr.slice(0, 15)){
  console.log(('#' + r.k).padEnd(10) + String(r.n).padStart(8) + r.dur.toFixed(2).padStart(8) +
    r.iou.toFixed(3).padStart(10) + r.gd.toFixed(2).padStart(11) +
    '  ' + fmt(r.t0) + ' – ' + fmt(r.t1));
}
const hi = arr.filter(r => r.iou > 0.3);
console.log('\nIoU 中位 > 0.3 的对（框明显重叠 = 疑似同一人被检两次）：' + hi.length);
const near = arr.filter(r => r.gd < 1.0);
console.log('地面距离中位 < 1.0 m 的对（疑似同一人）：' + near.length);
for (const r of near.slice(0, 10)){
  console.log('  #' + r.k + '  共存 ' + r.n + ' 帧 ' + r.dur.toFixed(2) + ' s  IoU ' +
    r.iou.toFixed(3) + '  地面 ' + r.gd.toFixed(2) + ' m  ' + fmt(r.t0) + '–' + fmt(r.t1));
}
