/* 用页面原函数 trackRows（收紧后）重新生成追踪结果，落盘给 python 色度实验用。 */
const fs = require('fs');
const path = require('path');
const ROOT = 'P:/tracknet';
const T = require(path.join(ROOT, '_t_fix_extract.js'));

const st = JSON.parse(fs.readFileSync(path.join(ROOT, 'app_state.json'), 'utf8'));
const KEY = Object.keys(st).find(k => k.indexOf('annot.mp4') >= 0);
T.setCourt(st[KEY].court);

const VAR = process.argv[2] || 'ylp640_256';
const d = JSON.parse(fs.readFileSync(path.join(ROOT, 'pose_exp_results.json'), 'utf8'));
const rows = d.people[VAR];
const Hi = T.courtTrackerHi();
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = T.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q = T.applyH(Hi, ft[0], ft[1]);
  if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360,
          ix: ft[0], iy: ft[1], box: [b[0], b[1], b[2], b[3]]};
};
const r = T.trackRows(rows, measure, true);
const out = [];
for (const [t, cur] of r.tracks){
  const dets = [];
  for (const e of cur){
    const p = e[4] || {};
    dets.push({id: e[0], ix: e[1], iy: e[2], bbox: p.bbox, kpts: p.kpts, score: p.score});
  }
  out.push({t, dets});
}
const file = path.join(ROOT, '_t_tracks_new_' + VAR + '.json');
fs.writeFileSync(file, JSON.stringify({variant: VAR, nIds: r.nIds, nRelink: r.nRelink, rows: out}), 'utf8');
console.log('已写', file, ' 追踪号', r.nIds, ' 重连', r.nRelink, ' 帧', out.length);
