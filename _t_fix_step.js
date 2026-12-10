/* 分支A「一顿一顿」量化 + 口径对齐检查（只读实验，不改 index.html）

用户 2026-12-08 观察：「A 走 6 步虽然直，但脚点却是一顿一顿的」。

要分清两件事：
  ① 口径差异：页面里 raw/tri/kf 三档画的是 footPtOf（躯干x、框底y 修正）的地面点，
     而 brA 画的是 **左右脚踝锚点的中点**（footFixTracks 里 (pL+pR)/2）。
     双脚中点在双支撑期本来就不动 —— 走路时天然「停—走—停」。
  ② 算法本身：支撑段整段取中位锚定（段内完全不动）+ 摆动段匀速线性插值
     ⇒ 速度在段边界突变（加速度无穷大），视觉上像滑轨而不是迈步。

本脚本用 index.html 的原函数重算，并额外算：
  rawBody  = 现行 raw（躯干脚点）
  rawFeet  = 双踝地面投影中点（未修正）—— 与 brA 同口径的对照
  brA      = 现行分支A
  brA2     = 改进提议：支撑段内「首尾小窗中位 + 段内线性」，摆动段 smoothstep 插值
*/
const fs = require('fs');
const path = require('path');
const ROOT = 'P:/tracknet';

/* 复用 _t_fix_compare.js 的前半段（从 index.html 抓原函数 + 标定替身），
   顺带重新生成 _t_fix_extract.js（index.html 已改过，旧提取件过期）。 */
const cmp = fs.readFileSync(path.join(ROOT, '_t_fix_compare.js'), 'utf8').split('\n');
const cut = cmp.findIndex(l => l.startsWith('const T = require('));
if (cut < 0){ console.log('找不到 _t_fix_compare.js 的分段点'); process.exit(1); }
eval(cmp.slice(0, cut).join('\n'));
const T = require(path.join(ROOT, '_t_fix_extract.js'));

const st = JSON.parse(fs.readFileSync(path.join(ROOT, 'app_state.json'), 'utf8'));
const KEY = Object.keys(st).find(k => k.indexOf('annot.mp4') >= 0);
T.setCourt(st[KEY].court);

const VAR = process.argv[2] || 'ylp640_256';
const d = JSON.parse(fs.readFileSync(path.join(ROOT, 'pose_exp_results.json'), 'utf8'));
const rows = d.people[VAR];
const Hi = T.courtTrackerHi(), cam = T.fixCam();
if (!Hi || !cam){ console.log('标定不完整'); process.exit(1); }
{
  let worst = 0;
  for (const [u, v] of [[0.30, 0.85], [0.50, 0.70], [0.70, 0.60], [0.45, 0.92]]){
    const a = T.groundAtZ(cam, u, v, 0), b = T.applyH(Hi, u, v);
    if (!a || !b){ worst = Infinity; break; }
    worst = Math.max(worst, Math.hypot(a[0] - b[0], a[1] - b[1]));
  }
  if (!(worst < 1e-6)){ console.log('groundAtZ 自检失败', worst); process.exit(1); }
}

const measure = p => {
  const b = p && p.bbox; if (!b || b.length < 4) return null;
  const ft = T.footPtOf(p) || [(b[0]+b[2])/2, b[3]];
  const q = T.applyH(Hi, ft[0], ft[1]);
  if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2]-b[0])*640, h: (b[3]-b[1])*360, ix: ft[0], iy: ft[1], box: [b[0],b[1],b[2],b[3]]};
};
const tr = T.trackRows(rows, measure, true);

const VW = 1920, VH = 1080;
const byId = {};
for (let i = 0; i < tr.tracks.length; i++){
  const row = tr.tracks[i], t = row[0];
  for (const e of (row[1] || [])){
    const p = e[4] || {};
    const b = p.bbox; if (!b || b.length < 4) continue;
    const ft = T.footPtOf(p) || [(b[0]+b[2])/2, b[3]];
    const g = T.applyH(Hi, ft[0], ft[1]);
    if (!g || !isFinite(g[0]) || !isFinite(g[1])) continue;
    const kp = p.kpts || [];
    const ok = j => kp[j] && kp[j][2] >= 0.2;
    (byId[e[0]] = byId[e[0]] || []).push({
      i, t, g,
      aL: ok(15) ? [kp[15][0], kp[15][1]] : null,
      aR: ok(16) ? [kp[16][0], kp[16][1]] : null,
    });
  }
}

/* ---------- 改进提议 brA2：段内线性（首尾小窗中位）+ 摆动段 smoothstep ---------- */
function fixAnchor2(cam, tr_, flags, z){
  const keys = Object.keys(tr_).map(Number).sort((a, b) => a - b);
  const runs = [];
  let cur = [];
  for (const i of keys){
    if (flags[i]) cur.push(i);
    else { if (cur.length){ runs.push([cur[0], cur[cur.length - 1]]); cur = []; } }
  }
  if (cur.length) runs.push([cur[0], cur[cur.length - 1]]);
  const med = a => { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  const W = 3;                                   // 首尾小窗（帧）
  const STILL = 0.05;                            // 段内首尾位移 < 5 cm 视为真支撑，整段取中位
  const anc = [];
  for (const [i0, i1] of runs){
    const pts = {};
    for (let i = i0; i <= i1; i++){
      if (!(i in tr_)) continue;
      const g = T.groundAtZ(cam, tr_[i][0], tr_[i][1], z);
      if (g) pts[i] = g;
    }
    const ks = Object.keys(pts).map(Number).sort((a, b) => a - b);
    if (!ks.length) continue;
    const head = ks.slice(0, W), tail = ks.slice(-W);
    const hx = med(head.map(i => pts[i][0])), hy = med(head.map(i => pts[i][1]));
    const tx = med(tail.map(i => pts[i][0])), ty = med(tail.map(i => pts[i][1]));
    const mx = med(ks.map(i => pts[i][0])), my = med(ks.map(i => pts[i][1]));
    const still = Math.hypot(tx - hx, ty - hy) < STILL;
    anc.push({i0, i1, still, hx, hy, tx, ty, mx, my, ks});
  }
  if (!anc.length) return null;
  const pf = {};
  for (const i of keys){
    const hit = anc.find(a => a.i0 <= i && i <= a.i1);
    if (hit){
      if (hit.still || hit.ks.length < 2){ pf[i] = [hit.mx, hit.my]; continue; }
      const w = (i - hit.i0) / Math.max(1, hit.i1 - hit.i0);
      pf[i] = [hit.hx + w * (hit.tx - hit.hx), hit.hy + w * (hit.ty - hit.hy)];
      continue;
    }
    const pv = anc.filter(a => a.i1 < i), nx = anc.filter(a => a.i0 > i);
    const endOf = a => (a.still ? [a.mx, a.my] : [a.tx, a.ty]);
    const startOf = a => (a.still ? [a.mx, a.my] : [a.hx, a.hy]);
    if (pv.length && nx.length){
      const a = endOf(pv[pv.length - 1]), b = startOf(nx[0]);
      let w = (i - pv[pv.length - 1].i1) / (nx[0].i0 - pv[pv.length - 1].i1);
      w = w * w * (3 - 2 * w);                  // smoothstep：两端速度为 0
      pf[i] = [a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1])];
    } else if (pv.length){ const a = endOf(pv[pv.length - 1]); pf[i] = [a[0], a[1]]; }
    else { const b = startOf(nx[0]); pf[i] = [b[0], b[1]]; }
  }
  return pf;
}

const K = T.FIX_TRI_K;
const modes = {rawBody: [], rawFeet: [], brA: [], brA2: []};
let nTrack = 0, nNoBrA = 0;
for (const id in byId){
  const s = byId[id];
  if (s.length < 30) continue;
  nTrack++;
  const o = {t: s.map(q => q.t), i: s.map(q => q.i)};
  o.rawBody = s.map(q => q.g);
  o.tri = s.map((q, k) => {
    let sw = 0, sx = 0, sy = 0;
    for (let j = -K; j <= K; j++){
      const m = k + j; if (m < 0 || m >= s.length) continue;
      if (Math.abs(s[m].i - q.i) > K + 1) continue;
      const w = K + 1 - Math.abs(j);
      sw += w; sx += w * s[m].g[0]; sy += w * s[m].g[1];
    }
    return [sx / sw, sy / sw];
  });
  /* 双踝地面投影中点（未修正） */
  o.rawFeet = s.map(q => {
    if (!q.aL || !q.aR) return null;
    const gl = T.groundAtZ(cam, q.aL[0], q.aL[1], T.FIX_ZA);
    const gr = T.groundAtZ(cam, q.aR[0], q.aR[1], T.FIX_ZA);
    if (!gl || !gr) return null;
    return [(gl[0] + gr[0]) / 2, (gl[1] + gr[1]) / 2];
  });
  const pxL = {}, pxR = {}, nL = {}, nR = {};
  for (const q of s){
    if (q.aL){ pxL[q.i] = [q.aL[0] * VW, q.aL[1] * VH]; nL[q.i] = q.aL; }
    if (q.aR){ pxR[q.i] = [q.aR[0] * VW, q.aR[1] * VH]; nR[q.i] = q.aR; }
  }
  const stc = T.fixViterbi(pxL, pxR);
  o.brA = null; o.brA2 = null;
  if (stc){
    const pL = T.fixAnchor(cam, nL, stc.L, T.FIX_ZA), pR = T.fixAnchor(cam, nR, stc.R, T.FIX_ZA);
    const qL = fixAnchor2(cam, nL, stc.L, T.FIX_ZA), qR = fixAnchor2(cam, nR, stc.R, T.FIX_ZA);
    if (pL && pR) o.brA = s.map(q => (pL[q.i] && pR[q.i]) ? [(pL[q.i][0] + pR[q.i][0]) / 2, (pL[q.i][1] + pR[q.i][1]) / 2] : null);
    if (qL && qR) o.brA2 = s.map(q => (qL[q.i] && qR[q.i]) ? [(qL[q.i][0] + qR[q.i][0]) / 2, (qL[q.i][1] + qR[q.i][1]) / 2] : null);
  }
  if (!o.brA) nNoBrA++;
  for (const m of ['rawBody', 'rawFeet', 'brA', 'brA2']){
    if (!o[m]) continue;
    const steps = [], acc = [];
    for (let k = 1; k < s.length; k++){
      if (s[k].i - s[k - 1].i !== 1) continue;
      const a = o[m][k], b = o[m][k - 1];
      if (!a || !b) continue;
      steps.push({d: Math.hypot(a[0] - b[0], a[1] - b[1]), k});
    }
    for (let j = 1; j < steps.length; j++) acc.push(Math.abs(steps[j].d - steps[j - 1].d));
    /* 停顿段：连续 d < 1e-4 的帧 */
    let runsN = 0, runLen = 0, stillFrames = 0;
    for (const st2 of steps){
      if (st2.d < 1e-4){ runLen++; stillFrames++; }
      else { if (runLen >= 3) runsN++; runLen = 0; }
    }
    if (runLen >= 3) runsN++;
    /* 与躯干脚点(rawBody)的偏离 */
    const dev = [];
    for (let k = 0; k < s.length; k++){
      const a = o[m][k], b = o.rawBody[k];
      if (a && b) dev.push(Math.hypot(a[0] - b[0], a[1] - b[1]));
    }
    modes[m].push({steps: steps.map(x => x.d), acc, runsN, stillFrames, n: steps.length, dev,
                   dur: (s[s.length - 1].t - s[0].t)});
  }
}

const q = (v, p) => { if (!v.length) return NaN; const s2 = v.slice().sort((a, b) => a - b); return s2[Math.min(s2.length - 1, Math.floor(s2.length * p))]; };
const allSteps = m => modes[m].flatMap(x => x.steps);
const allAcc = m => modes[m].flatMap(x => x.acc);
const allDev = m => modes[m].flatMap(x => x.dev);
const pad = (s, n) => String(s).padStart(n);
const out = [];
out.push('变体 ' + VAR + '  轨迹 ' + nTrack + ' 条（≥30 帧），其中无分支A 的 ' + nNoBrA + ' 条');
out.push('');
out.push('口径       帧对数  位移中位  位移p95   位移最大 | 速度突变  速度突变 | 完全不动  每秒停顿 | 偏离躯干脚点');
out.push('           (n)      (m)       (m)       (m)    |  中位(m)   p95(m)  |  帧占比    段数/秒  |   中位(m)');
for (const m of ['rawBody', 'rawFeet', 'brA', 'brA2']){
  const S = allSteps(m), A = allAcc(m), D = allDev(m);
  const nStill = modes[m].reduce((a, x) => a + x.stillFrames, 0);
  const nAll = modes[m].reduce((a, x) => a + x.n, 0);
  const dur = modes[m].reduce((a, x) => a + x.dur, 0);
  const runsN = modes[m].reduce((a, x) => a + x.runsN, 0);
  out.push(m.padEnd(9) + pad(nAll, 8) + pad(q(S, .5).toFixed(4), 10) + pad(q(S, .95).toFixed(4), 10)
    + pad(S.length ? Math.max(...S).toFixed(4) : 'nan', 10) + ' |'
    + pad(q(A, .5).toFixed(4), 10) + pad(q(A, .95).toFixed(4), 10) + ' |'
    + pad((100 * nStill / Math.max(1, nAll)).toFixed(1) + '%', 9)
    + pad((runsN / Math.max(1e-9, dur)).toFixed(2), 10) + ' |'
    + pad(q(D, .5).toFixed(3), 11));
}
const txt = out.join('\n');
fs.writeFileSync(path.join(ROOT, '_t_fix_step.txt'), txt, 'utf8');
console.log(txt);
