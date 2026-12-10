/* 核对「追踪号严禁复用」：每条轨迹相邻两次出现的地面位移、以及是否存在换人迹象。
   用页面原函数 trackRows（index.html 改动后重新抽取）。 */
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
console.log('变体', VAR, ' 追踪号', r.nIds, ' 已退役', r.nRetired, ' 重连', r.nRelink);

/* 每条轨迹：相邻两次出现的地面位移 */
const byId = {};
for (let i = 0; i < r.tracks.length; i++){
  const [t, cur] = r.tracks[i];
  for (const e of cur){
    const p = e[4] || {};
    const m = measure(p);
    if (!m) continue;
    (byId[e[0]] = byId[e[0]] || []).push({i, t, f: m.f, h: m.h, w: m.w});
  }
}
let nStep = 0, nOver125 = 0, nOver045 = 0, worst = 0, worstId = -1;
const suspicious = [];
for (const id in byId){
  const s = byId[id];
  let mx = 0;
  for (let k = 1; k < s.length; k++){
    const gap = s[k].i - s[k - 1].i;
    const st = Math.hypot(s[k].f[0] - s[k - 1].f[0], s[k].f[1] - s[k - 1].f[1]);
    nStep++;
    if (st > 1.25){ nOver125++; suspicious.push({id, t: s[k].t, st, gap}); }
    if (st > 0.45) nOver045++;
    if (st > mx) mx = st;
  }
  if (mx > worst){ worst = mx; worstId = id; }
}
console.log('相邻出现对', nStep, ' >1.25 m（换人嫌疑）', nOver125,
            ' >0.45 m（跳变/重连）', nOver045,
            ' 最大位移', worst.toFixed(3), 'm（#' + worstId + '）');

/* 换人迹象：把每条轨迹按时间切成前后两半，比较中位位置与框高 */
const med = a => { const b = a.slice().sort((x, y) => x - y); return b.length ? b[b.length >> 1] : 0; };
console.log('\n=== 前后半段中位位置差 > 2.0 m 的轨迹（可能是换人） ===');
let nSw = 0;
for (const id in byId){
  const s = byId[id];
  if (s.length < 30) continue;
  const h = s.length >> 1;
  const A = s.slice(0, h), B = s.slice(h);
  const dx = med(B.map(q => q.f[0])) - med(A.map(q => q.f[0]));
  const dy = med(B.map(q => q.f[1])) - med(A.map(q => q.f[1]));
  const dh = med(B.map(q => q.h)) - med(A.map(q => q.h));
  const dist = Math.hypot(dx, dy);
  if (dist > 2.0){
    nSw++;
    console.log('  #' + id, ' n=' + s.length,
      ' 前半 y中位', med(A.map(q => q.f[1])).toFixed(2), '框高', med(A.map(q => q.h)).toFixed(0),
      ' 后半 y中位', med(B.map(q => q.f[1])).toFixed(2), '框高', med(B.map(q => q.h)).toFixed(0),
      ' 位移', dist.toFixed(2), 'm');
  }
}
if (!nSw) console.log('  无');

/* 同帧重复：两个号同帧且地面距离 < 0.5 m */
let nDup = 0;
for (let i = 0; i < r.tracks.length; i++){
  const cur = r.tracks[i][1];
  const g = [];
  for (const e of cur){ const m = measure(e[4] || {}); if (m) g.push({id: e[0], f: m.f}); }
  for (let a = 0; a < g.length; a++) for (let b = a + 1; b < g.length; b++){
    if (Math.hypot(g[a].f[0] - g[b].f[0], g[a].f[1] - g[b].f[1]) < 0.5) nDup++;
  }
}
console.log('\n同帧两号地面距离 < 0.5 m 的帧次：', nDup);
console.log('轨迹寿命（帧）：中位', (() => {
  const L = Object.values(byId).map(s => s.length).sort((a, b) => a - b);
  return L[L.length >> 1];
})(), ' 最长', Math.max(...Object.values(byId).map(s => s.length)));
