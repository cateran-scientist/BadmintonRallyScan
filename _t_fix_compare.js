/* 170 s 四套脚点口径实测：直接用 index.html 的原函数（trackRows / footFixTracks
   依赖的 fixViterbi / fixAnchor / groundAtZ / solve3 / kf* / footPtOf 口径）。

   用户 2026-12-07 要求：跑 170 s 数据做实验，比较 4 套口径的脚点平滑度。

   ★ 指标不依赖「静止段」假设（用户问过「你怎么得到真正静止段的视频的？」
     —— 答：没有真正的静止段，之前用的是「滑窗 1 s 位移 < 0.5 m」的代理判据。
     本脚本改用**无假设**的指标）：
     · 相邻帧纵深位移 |ΔY|：物理上人一帧（1/30 s）不可能移动超过 ~0.3 m（9 m/s）
     · 纵深二阶差分（加速度）MAD：越大越抖
     · 纵向跳变次数：|ΔY| > 0.3 m
     · 与分支A 的差：另外三套相对分支A（锚定真值代理）的偏离
*/
const fs = require('fs');
const path = require('path');
const ROOT = 'P:/tracknet';

const src = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8').split('\n');
const NAMES = ['courtZones','lineByType','courtIntersect','solveLinear','homographyFromPairs',
               'homographyFromCourt','inv3','applyH','kfClampAxis','kfNew','kfPredict',
               'kfInnovate','kfUpdate','hungarian','boxContRatio','courtEdgeDist','trackRows',
               'solve3','fixCam','groundAtZ','fixEmit','fixTrans','fixViterbi','fixAnchor',
               'footPtOf'];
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
parts.push('const RELINK_JUMP_MAX = 1.20, RELINK_VMAX = 8.0;');
parts.push('const OCC_CONT = 0.20;');
parts.push('const KF_F = [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]];');
parts.push('const KF_FT = [[1, 0, 0], [1, 1, 0], [0.5, 1, 1]];');
parts.push('const KF_Q = (() => { const q = 1e-7; return [[q/20, q/8, q/6],[q/8, q/3, q/2],[q/6, q/2, q]]; })();');
parts.push('const KF_R = 0.12 * 0.12;');
parts.push('const KF_VMAX = 12 / 30, KF_AMAX = 5.5 / (30 * 30);');
parts.push('const FIX_ZA = 0.08, FIX_SIG_KP = 2.5, FIX_SIG_STILL = FIX_SIG_KP * Math.SQRT2;');
parts.push('const FIX_SIG_SWING = 18.0, FIX_SWITCH = 2.2, FIX_AIR = 0.5, FIX_MINRUN = 5, FIX_TRI_K = 3;');
parts.push('const FIX_STATES = [[0, 0], [0, 1], [1, 0], [1, 1]];');
parts.push('function mat3mul(a,b){const r=[[0,0,0],[0,0,0],[0,0,0]];for(let i=0;i<3;i++)for(let j=0;j<3;j++)for(let k=0;k<3;k++)r[i][j]+=a[i][k]*b[k][j];return r;}');
/* 页面里 fixCam 依赖 courtZones/homographyFromCourt/homographyFromNetPlane，
   这里用标定数据现算后直接替换 */
parts.push(`
let _courtData = null;
function lineByType(t){
  if (!_courtData) return null;
  const L = _courtData.lines.filter(l => l.type === t);
  if (!L.length) return null;
  L.sort((a,b)=>Math.hypot(b.p2[0]-b.p1[0],b.p2[1]-b.p1[1])-Math.hypot(a.p2[0]-a.p1[0],a.p2[1]-a.p1[1]));
  return L[0];
}
function lineEq(l){ const [x1,y1]=l.p1,[x2,y2]=l.p2; return [y2-y1, x1-x2, x2*y1-x1*y2]; }
function courtIntersect(a, b){
  if (!a || !b) return null;
  const [a1,b1,c1]=lineEq(a),[a2,b2,c2]=lineEq(b); const det=a1*b2-a2*b1;
  if (Math.abs(det) < 1e-12) return null;
  return [(b1*c2-b2*c1)/det, (c1*a2-c2*a1)/det];
}
function courtZones(){
  const L=lineByType('left'), R=lineByType('right'), N=lineByType('net');
  if (!L||!R||!N) return null;
  const NL=courtIntersect(N,L), NR=courtIntersect(N,R);
  const NB=lineByType('near'), FB=lineByType('far');
  if (!NB||!FB) return null;
  const nBL=courtIntersect(NB,L), nBR=courtIntersect(NB,R);
  const fBL=courtIntersect(FB,L), fBR=courtIntersect(FB,R);
  if (!NL||!NR||!nBL||!nBR||!fBL||!fBR) return null;
  return {court:[nBL,nBR,fBR,fBL], netL:NL, netR:NR};
}
function homographyFromCourt(z){
  return homographyFromPairs([[0,0],[COURT_W,0],[COURT_W,COURT_L],[0,COURT_L]], z.court);
}
function netPlaneCorners(){
  const N=lineByType('net'), B=lineByType('net_band');
  const L=lineByType('post_l'), R=lineByType('post_r');
  if (!N||!B||!L||!R) return null;
  const bl=courtIntersect(N,L), br=courtIntersect(N,R);
  const tr=courtIntersect(B,R), tl=courtIntersect(B,L);
  if (!bl||!br||!tr||!tl) return null;
  return {bl,br,tr,tl};
}
function homographyFromNetPlane(){
  const np = netPlaneCorners(); if (!np) return null;
  return homographyFromPairs([[0,0],[COURT_W,0],[COURT_W,1.55],[0,1.55]], [np.bl,np.br,np.tr,np.tl]);
}
function cameraFromPlanes(Hg, Hn){
  const col=(H,i)=>[H[0][i],H[1][i],H[2][i]];
  const g1=col(Hg,0), g2=col(Hg,1), g3=col(Hg,2);
  const n1=col(Hn,0), n2=col(Hn,1), n3=col(Hn,2);
  const target=[6.70*g2[0]+g3[0], 6.70*g2[1]+g3[1], 6.70*g2[2]+g3[2]];
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const den=dot(n1,n1)+dot(n3,n3);
  if (Math.abs(den)<1e-12) return null;
  const s=(dot(n1,g1)+dot(n3,target))/den;
  const p3=[s*n2[0], s*n2[1], s*n2[2]];
  return [[g1[0],g2[0],p3[0],g3[0]],[g1[1],g2[1],p3[1],g3[1]],[g1[2],g2[2],p3[2],g3[2]]];
}
function fixCam(){
  const z=courtZones(); if(!z) return null;
  const Hg=homographyFromCourt(z); if(!Hg) return null;
  const Hn=homographyFromNetPlane();
  const P=Hn?cameraFromPlanes(Hg,Hn):null;
  if(!P) return null;
  const col=i=>[P[0][i],P[1][i],P[2][i]];
  return {P,c1:col(0),c2:col(1),c3:col(2),p4:col(3),Hg};
}
function courtTrackerHi(){
  const z=courtZones(); if(!z) return null;
  const Hg=homographyFromCourt(z);
  return Hg?inv3(Hg):null;
}
function setCourt(d){ _courtData = d; }
module.exports = {trackRows, footPtOf, fixViterbi, fixAnchor, groundAtZ, fixCam,
                  kfNew, kfPredict, kfInnovate, kfUpdate, courtTrackerHi, applyH,
                  setCourt, COURT_W, COURT_L,
                  FIX_ZA, FIX_MINRUN, FIX_TRI_K};
`);
fs.writeFileSync(path.join(ROOT, '_t_fix_extract.js'), parts.join('\n\n'), 'utf8');
const T = require(path.join(ROOT, '_t_fix_extract.js'));

const st = JSON.parse(fs.readFileSync(path.join(ROOT, 'app_state.json'), 'utf8'));
const KEY = Object.keys(st).find(k => k.indexOf('annot.mp4') >= 0);
T.setCourt(st[KEY].court);

const VAR = process.argv[2] || 'ylp640_256';
const d = JSON.parse(fs.readFileSync(path.join(ROOT, 'pose_exp_results.json'), 'utf8'));
const rows = d.people[VAR];
console.log('变体', VAR, '帧', rows.length);

const Hi = T.courtTrackerHi();
const cam = T.fixCam();
if (!Hi || !cam){ console.log('标定不完整（缺网面线 post_l/post_r/net_band）'); process.exit(1); }
console.log('相机可用，踝高 z_a =', T.FIX_ZA, 'm');

/* ★ 自检：z=0 时 groundAtZ 必须与地面单应一致（第一版 p4 符号写反，Y 全成负值） */
{
  let worst = 0;
  for (const [u, v] of [[0.30, 0.85], [0.50, 0.70], [0.70, 0.60], [0.45, 0.92]]){
    const a = T.groundAtZ(cam, u, v, 0), b = T.applyH(Hi, u, v);
    if (!a || !b){ worst = Infinity; break; }
    worst = Math.max(worst, Math.hypot(a[0] - b[0], a[1] - b[1]));
  }
  console.log('自检 groundAtZ(z=0) vs 地面单应：最大差 ' + worst.toExponential(2) + ' m' +
              (worst < 1e-6 ? '  ✓' : '  ✗ 反投影有错'));
  if (!(worst < 1e-6)) process.exit(1);
}

const measure = p => {
  const b = p && p.bbox; if (!b || b.length < 4) return null;
  const ft = T.footPtOf(p) || [(b[0]+b[2])/2, b[3]];
  const q = T.applyH(Hi, ft[0], ft[1]);
  if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2]-b[0])*640, h: (b[3]-b[1])*360, ix: ft[0], iy: ft[1],
          box: [b[0],b[1],b[2],b[3]]};
};

const tr = T.trackRows(rows, measure, true);
console.log('追踪完成：重连', tr.nRelink || 0, '次');

/* ===== 与页面 footFixTracks 同口径，摊平 + 四套 ===== */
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

const K = T.FIX_TRI_K;
const out = {};
let nNoBrA = 0;
for (const id in byId){
  const s = byId[id];
  if (s.length < 3) continue;
  const o = {t: s.map(q=>q.t), i: s.map(q=>q.i)};
  o.raw = s.map(q=>q.g);
  o.tri = s.map((q, k) => {
    let sw=0, sx=0, sy=0;
    for (let j=-K; j<=K; j++){
      const m = k+j; if (m<0 || m>=s.length) continue;
      if (Math.abs(s[m].i - q.i) > K+1) continue;
      const w = K+1-Math.abs(j);
      sw += w; sx += w*s[m].g[0]; sy += w*s[m].g[1];
    }
    return [sx/sw, sy/sw];
  });
  const kf = T.kfNew(s[0].g[0], s[0].g[1]);
  o.kf = [];
  for (let k = 0; k < s.length; k++){
    if (k > 0){
      const steps = Math.max(1, s[k].i - s[k-1].i);
      for (let q = 0; q < steps; q++) T.kfPredict(kf);
    }
    const r = T.kfInnovate(kf, s[k].g);
    T.kfUpdate(kf, r[0], r[1]);
    o.kf.push([kf.p[0], kf.p[1]]);
  }
  o.brA = null;
  const pxL={}, pxR={}, nL={}, nR={};
  for (const q of s){
    if (q.aL){ pxL[q.i]=[q.aL[0]*VW, q.aL[1]*VH]; nL[q.i]=q.aL; }
    if (q.aR){ pxR[q.i]=[q.aR[0]*VW, q.aR[1]*VH]; nR[q.i]=q.aR; }
  }
  const stc = T.fixViterbi(pxL, pxR);
  if (stc){
    const pL = T.fixAnchor(cam, nL, stc.L, T.FIX_ZA);
    const pR = T.fixAnchor(cam, nR, stc.R, T.FIX_ZA);
    if (pL && pR){
      o.brA = s.map(q => (pL[q.i] && pR[q.i])
        ? [(pL[q.i][0]+pR[q.i][0])/2, (pL[q.i][1]+pR[q.i][1])/2] : null);
    }
  }
  if (!o.brA) nNoBrA++;
  out[id] = o;
}
console.log('追踪号', Object.keys(out).length, '个；分支A 无解', nNoBrA, '条');

/* ===== 指标 ===== */
function stats(arrOf, mode){
  const dY = [], acc = [];
  let nJump = 0, nPair = 0;
  for (const id in arrOf){
    const o = arrOf[id];
    const arr = o[mode];
    if (!arr) continue;
    for (let k = 1; k < arr.length; k++){
      const a = arr[k-1], b = arr[k];
      if (!a || !b) continue;
      if (o.i[k] - o.i[k-1] !== 1) continue;          /* 只看相邻帧 */
      const dy = Math.abs(b[1] - a[1]);
      dY.push(dy); nPair++;
      if (dy > 0.30) nJump++;                          /* 一帧纵深跳 0.3 m = 9 m/s，物理不可能 */
    }
    for (let k = 2; k < arr.length; k++){
      const a = arr[k-2], b = arr[k-1], c = arr[k];
      if (!a || !b || !c) continue;
      if (o.i[k] - o.i[k-2] !== 2) continue;
      acc.push(Math.abs(c[1] - 2*b[1] + a[1]));
    }
  }
  const med = v => { if (!v.length) return NaN; const s=[...v].sort((x,y)=>x-y); return s[Math.floor(s.length/2)]; };
  const p95 = v => { if (!v.length) return NaN; const s=[...v].sort((x,y)=>x-y); return s[Math.floor(s.length*0.95)]; };
  return {n: nPair, medDY: med(dY), p95DY: p95(dY), nJump,
          medAcc: med(acc), p95Acc: p95(acc)};
}

const MODES = [['raw','① 无修正'], ['tri','② 时域平滑'], ['kf','③ 卡尔曼'], ['brA','④ 分支A']];
console.log('\n=== 170 s 四套脚点口径（纵深 Y，单位米）===');
console.log('口径'.padEnd(14) + '相邻帧对'.padStart(9) + '|ΔY|中位'.padStart(11) +
            '|ΔY|p95'.padStart(10) + '跳变>0.3m'.padStart(11) +
            '二阶差分中位'.padStart(13) + '二阶p95'.padStart(10));
for (const [k, label] of MODES){
  const r = stats(out, k);
  console.log(label.padEnd(14) + String(r.n).padStart(9) + r.medDY.toFixed(4).padStart(11) +
    r.p95DY.toFixed(4).padStart(10) + String(r.nJump).padStart(11) +
    r.medAcc.toFixed(4).padStart(13) + r.p95Acc.toFixed(4).padStart(10));
}

/* 与分支A 的偏离（把分支A 当「锚定真值代理」） */
console.log('\n=== 相对分支A 的纵深偏离（米）===');
console.log('口径'.padEnd(14) + '中位'.padStart(10) + 'p90'.padStart(10) + 'p95'.padStart(10) + '样本'.padStart(9));
for (const [k, label] of MODES){
  if (k === 'brA') continue;
  const v = [];
  for (const id in out){
    const o = out[id];
    const arr = o[k], ref = o.brA;
    if (!arr || !ref) continue;
    for (let j = 0; j < arr.length; j++){
      if (!arr[j] || !ref[j]) continue;
      v.push(Math.abs(arr[j][1] - ref[j][1]));
    }
  }
  const s = [...v].sort((a,b)=>a-b);
  const q = p => s.length ? s[Math.floor(s.length*p)] : NaN;
  console.log(label.padEnd(14) + q(0.5).toFixed(4).padStart(10) + q(0.9).toFixed(4).padStart(10) +
    q(0.95).toFixed(4).padStart(10) + String(v.length).padStart(9));
}

/* 353/354 那例：0:11.73~0:11.90 */
const fmt = t => Math.floor(t/60) + ':' + (t - 60*Math.floor(t/60)).toFixed(2).padStart(5,'0');
console.log('\n=== 0:11.70~0:11.90（353/354 那例）纵深 Y ===');
for (const id in out){
  const o = out[id];
  const hit = [];
  for (let j = 0; j < o.t.length; j++){
    if (o.t[j] > 11.70 && o.t[j] < 11.92){
      hit.push([o.t[j], o.raw[j] ? o.raw[j][1] : null, o.tri[j] ? o.tri[j][1] : null,
                o.kf[j] ? o.kf[j][1] : null, o.brA && o.brA[j] ? o.brA[j][1] : null]);
    }
  }
  if (!hit.length) continue;
  console.log('  #' + id);
  for (const h of hit){
    console.log('    ' + fmt(h[0]) +
      '  原始 ' + (h[1]==null?'   —  ':h[1].toFixed(3)) +
      '  平滑 ' + (h[2]==null?'   —  ':h[2].toFixed(3)) +
      '  卡尔曼 ' + (h[3]==null?'   —  ':h[3].toFixed(3)) +
      '  分支A ' + (h[4]==null?'   —  ':h[4].toFixed(3)));
  }
}
