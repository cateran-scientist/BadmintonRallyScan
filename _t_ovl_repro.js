/* 复现截图里「修正标记与倒三角不重合」：用页面原函数算 4 套口径，
   把地面坐标用 cam.Hg 投回图像，与图像脚点 fimg（倒三角用的同一个数）比像素差。 */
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
const cam = T.fixCam();
console.log('变体', VAR, '帧', rows.length, ' Hi', !!Hi, ' cam', !!cam);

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

const VW = 1920, VH = 1080;
const byId = {};
for (let i = 0; i < tr.tracks.length; i++){
  const row = tr.tracks[i], t = row[0];
  for (const e of (row[1] || [])){
    const p = e[4] || {};
    const b = p.bbox; if (!b || b.length < 4) continue;
    const ft = T.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
    const g = T.applyH(Hi, ft[0], ft[1]);
    if (!g || !isFinite(g[0]) || !isFinite(g[1])) continue;
    const kp = p.kpts || [];
    const ok = j => kp[j] && kp[j][2] >= 0.2;
    (byId[e[0]] = byId[e[0]] || []).push({i, t, g, ft,
      aL: ok(15) ? [kp[15][0], kp[15][1]] : null,
      aR: ok(16) ? [kp[16][0], kp[16][1]] : null});
  }
}
const K = T.FIX_TRI_K;
const out = {};
for (const id in byId){
  const s = byId[id]; if (s.length < 3) continue;
  const o = {t: s.map(q => q.t), i: s.map(q => q.i), fimg: s.map(q => q.ft)};
  o.raw = s.map(q => q.g);
  o.tri = s.map((q, k) => {
    let sw = 0, sx = 0, sy = 0;
    for (let j = -K; j <= K; j++){
      const m = k + j; if (m < 0 || m >= s.length) continue;
      if (Math.abs(s[m].i - q.i) > K + 1) continue;
      const w = K + 1 - Math.abs(j); sw += w; sx += w * s[m].g[0]; sy += w * s[m].g[1];
    }
    return [sx / sw, sy / sw];
  });
  const kf = T.kfNew(s[0].g[0], s[0].g[1]);
  o.kf = [];
  for (let k = 0; k < s.length; k++){
    if (k > 0){ const steps = Math.max(1, s[k].i - s[k - 1].i); for (let q = 0; q < steps; q++) T.kfPredict(kf); }
    const r = T.kfInnovate(kf, s[k].g); T.kfUpdate(kf, r[0], r[1]);
    o.kf.push([kf.p[0], kf.p[1]]);
  }
  o.brA = null;
  const pxL = {}, pxR = {}, nL = {}, nR = {};
  for (const q of s){
    if (q.aL){ pxL[q.i] = [q.aL[0] * VW, q.aL[1] * VH]; nL[q.i] = q.aL; }
    if (q.aR){ pxR[q.i] = [q.aR[0] * VW, q.aR[1] * VH]; nR[q.i] = q.aR; }
  }
  const stc = T.fixViterbi(pxL, pxR);
  if (stc){
    const pL = T.fixAnchor(cam, nL, stc.L, T.FIX_ZA), pR = T.fixAnchor(cam, nR, stc.R, T.FIX_ZA);
    if (pL && pR) o.brA = s.map(q => (pL[q.i] && pR[q.i])
      ? [(pL[q.i][0] + pR[q.i][0]) / 2, (pL[q.i][1] + pR[q.i][1]) / 2] : null);
  }
  out[id] = o;
}

/* ===== 关键：把地面坐标投回图像，与 fimg 比像素差 ===== */
const W = 640, H = 360;                      /* 截图尺度 */
const dist = {raw: [], tri: [], kf: [], brA: []};
for (const id in out){
  const o = out[id];
  for (let k = 0; k < o.t.length; k++){
    for (const m of ['raw', 'tri', 'kf', 'brA']){
      const a = o[m] && o[m][k]; if (!a) continue;
      const q = T.applyH(cam.Hg, a[0], a[1]);
      if (!q || !isFinite(q[0]) || !isFinite(q[1])) continue;
      const f = o.fimg[k];
      dist[m].push(Math.hypot((q[0] - f[0]) * W, (q[1] - f[1]) * H));
    }
  }
}
console.log('\n=== 叠加标记 vs 倒三角 像素差（640x360 尺度）===');
for (const m of ['raw', 'tri', 'kf', 'brA']){
  const s = dist[m].slice().sort((a, b) => a - b);
  const q = p => s.length ? s[Math.floor(s.length * p)] : NaN;
  console.log(m.padEnd(5) + ' n=' + String(s.length).padStart(6) +
    '  中位 ' + q(0.5).toFixed(3).padStart(8) +
    '  p95 ' + q(0.95).toFixed(3).padStart(8) +
    '  最大 ' + (s.length ? s[s.length - 1].toFixed(3) : '—').padStart(9));
}

/* ===== 找截图那一帧：#15 #6 #19 #20 同时在场 ===== */
const want = [15, 6, 19, 20].map(String);
console.log('\n=== 找 #15/#6/#19/#20 同时存在的帧 ===');
let found = 0;
for (let i = 0; i < tr.tracks.length && found < 3; i++){
  const ids = (tr.tracks[i][1] || []).map(e => String(e[0]));
  if (want.every(w => ids.includes(w))){
    found++;
    const t = tr.tracks[i][0];
    console.log('\n帧 i=' + i + '  t=' + t.toFixed(3));
    for (const e of tr.tracks[i][1]){
      const p = e[4]; const b = p.bbox;
      const ft = T.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
      const o = out[String(e[0])];
      const k = o ? o.t.findIndex(x => Math.abs(x - t) < 1e-6) : -1;
      const line = '  #' + String(e[0]).padStart(3) +
        '  框x[' + (b[0] * W).toFixed(0) + ',' + (b[2] * W).toFixed(0) + ']' +
        '  倒三角(' + (ft[0] * W).toFixed(1) + ',' + (ft[1] * H).toFixed(1) + ')';
      if (k >= 0){
        const pp = m => {
          const a = o[m] && o[m][k]; if (!a) return '   —   ';
          const q = T.applyH(cam.Hg, a[0], a[1]);
          return '(' + (q[0] * W).toFixed(1) + ',' + (q[1] * H).toFixed(1) + ')';
        };
        console.log(line + '  平滑' + pp('tri') + ' 卡尔曼' + pp('kf') + ' 分支A' + pp('brA'));
      } else console.log(line + '  （无轨迹）');
    }
  }
}
if (!found) console.log('  没找到这 4 个号同时存在的帧');
