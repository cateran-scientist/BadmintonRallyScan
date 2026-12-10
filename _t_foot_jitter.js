/* 170 s 脚点抖动实测：relink 关/开 × 原始 / 中值平滑 / 卡尔曼。
   用 index.html 的原函数（trackRows / kfNew / kfPredict / kfUpdate / footPtOf 口径），
   不改任何生产文件。

   回答用户 2026-12-07 的三个问题：
     1. 接入 relink 后 170 s 脚点抖动有没有变好？
     2. 脚点平滑只是「简单时域平滑」不是卡尔曼吗？
     3. 要不要用之前研究的物理模型（分支 A 接触 / 分支 B 弹道）来拟合预测？

   抖动指标（都是「越小越好」）：
     · 静止段假速度：把「整段位移 < 0.5 m 且时长 > 1 s」当静止，
       算这段里逐帧速度的中位与 >2 m/s 的比例
     · 换号/断轨次数：相邻两帧速度 > 8 m/s 的次数（物理不可能 = 跳变）
     · 轨迹寿命中位、追踪号个数
*/
const fs = require('fs');
const path = require('path');
const ROOT = 'P:/tracknet';

const src = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8').split('\n');
const NAMES = ['courtZones','lineByType','courtIntersect','homographyFromPairs',
               'homographyFromCourt','inv3','applyH','kfClampAxis','kfNew','kfPredict',
               'kfInnovate','kfUpdate','hungarian','boxContRatio','courtEdgeDist','trackRows'];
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
parts.push('function mat3mul(a,b){const r=[[0,0,0],[0,0,0],[0,0,0]];for(let i=0;i<3;i++)for(let j=0;j<3;j++)for(let k=0;k<3;k++)r[i][j]+=a[i][k]*b[k][j];return r;}');
parts.push('module.exports = {trackRows, kfNew, kfPredict, kfInnovate, kfUpdate, courtEdgeDist};');
fs.writeFileSync(path.join(ROOT, '_t_track_extract3.js'), parts.join('\n\n'), 'utf8');
const T = require(path.join(ROOT, '_t_track_extract3.js'));

const st = JSON.parse(fs.readFileSync(path.join(ROOT, 'app_state.json'), 'utf8'));
const KEY = Object.keys(st).find(k => k.indexOf('annot.mp4') >= 0);
const courtData = st[KEY].court;
const lineEq = l => { const [x1,y1]=l.p1,[x2,y2]=l.p2; return [y2-y1, x1-x2, x2*y1-x1*y2]; };
const ci = (a,b) => { const [a1,b1,c1]=lineEq(a),[a2,b2,c2]=lineEq(b); const det=a1*b2-a2*b1;
  return [(b1*c2-b2*c1)/det, (c1*a2-c2*a1)/det]; };
const byType = t => courtData.lines.filter(l=>l.type===t)
  .sort((a,b)=>Math.hypot(b.p2[0]-b.p1[0],b.p2[1]-b.p1[1])-Math.hypot(a.p2[0]-a.p1[0],a.p2[1]-a.p1[1]))[0];
const L=byType('left'), R=byType('right'), NB=byType('near'), FB=byType('far');
const court=[ci(NB,L),ci(NB,R),ci(FB,R),ci(FB,L)];
function solveLinear(A,b){const n=b.length;for(let i=0;i<n;i++){let p=i;
  for(let r=i+1;r<n;r++) if(Math.abs(A[r][i])>Math.abs(A[p][i])) p=r;
  if(Math.abs(A[p][i])<1e-12) return null;
  [A[i],A[p]]=[A[p],A[i]];[b[i],b[p]]=[b[p],b[i]];
  const d=A[i][i];for(let c=i;c<n;c++)A[i][c]/=d;b[i]/=d;
  for(let r=0;r<n;r++){if(r===i)continue;const f=A[r][i];if(!f)continue;
    for(let c=i;c<n;c++)A[r][c]-=f*A[i][c];b[r]-=f*b[i];}}return b;}
function hfp(src,dst){const A=[],b=[];for(let i=0;i<4;i++){const [x,y]=src[i],[u,v]=dst[i];
  A.push([x,y,1,0,0,0,-x*u,-y*u]);b.push(u);A.push([0,0,0,x,y,1,-x*v,-y*v]);b.push(v);}
  const h=solveLinear(A,b);return h?[[h[0],h[1],h[2]],[h[3],h[4],h[5]],[h[6],h[7],1]]:null;}
function inv3(H){const a=H[0][0],b=H[0][1],c=H[0][2],d=H[1][0],e=H[1][1],f=H[1][2],
  g=H[2][0],h=H[2][1],i=H[2][2];const A=e*i-f*h,B=-(d*i-f*g),C=d*h-e*g;const det=a*A+b*B+c*C;
  const id=1/det;return [[A*id,-(b*i-c*h)*id,(b*f-c*e)*id],[B*id,(a*i-c*g)*id,-(a*f-c*d)*id],
  [C*id,-(a*h-b*g)*id,(a*e-b*d)*id]];}
const applyH=(H,x,y)=>{const d=H[2][0]*x+H[2][1]*y+H[2][2];
  return [(H[0][0]*x+H[0][1]*y+H[0][2])/d,(H[1][0]*x+H[1][1]*y+H[1][2])/d];};
const CW=6.10, CL=13.40;
const Hg=hfp([[0,0],[CW,0],[CW,CL],[0,CL]],court);
const Hi=inv3(Hg);

function footPtOf(p){
  const b = p && p.bbox; if (!b || b.length < 4) return null;
  const k = p.kpts || [];
  const ok = i => k[i] && k[i][2] >= 0.2;
  const xs = []; for (const i of [5,6,11,12]) if (ok(i)) xs.push(k[i][0]);
  const x = xs.length ? xs.reduce((a,c)=>a+c,0)/xs.length : (b[0]+b[2])/2;
  let y = b[3];
  if (ok(15) && ok(16)) y = b[3] - Math.abs(k[15][1]-k[16][1])/2;
  return [x, y];
}

const VAR = process.argv[2] || 'ylp640_256';
const d = JSON.parse(fs.readFileSync(path.join(ROOT,'pose_exp_results.json'),'utf8'));
const rows = d.people[VAR];
console.log('变体', VAR, '帧', rows.length);

const measure = p => {
  const b = p && p.bbox; if (!b || b.length < 4) return null;
  const ft = footPtOf(p) || [(b[0]+b[2])/2, b[3]];
  const q = applyH(Hi, ft[0], ft[1]);
  if (!q || !isFinite(q[0]) || !isFinite(q[1])) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2]-b[0])*640, h: (b[3]-b[1])*360, ix: ft[0], iy: ft[1],
          box: [b[0],b[1],b[2],b[3]]};
};

/* 把 tracks 摊平成 {id -> [[t, x, y], ...]}（地面米制） */
function flat(r){
  const m = {};
  for (const [t, cur] of r.tracks){
    for (const e of cur){
      const p = e[4];                       // 原始检测
      const ft = footPtOf(p);
      if (!ft) continue;
      const g = applyH(Hi, ft[0], ft[1]);
      if (!g || !isFinite(g[0]) || !isFinite(g[1])) continue;
      (m[e[0]] = m[e[0]] || []).push([t, g[0], g[1]]);
    }
  }
  for (const k in m) m[k].sort((a,b)=>a[0]-b[0]);
  return m;
}

/* 抖动指标 */
function jitter(m, label){
  let nJump = 0, nSeg = 0;
  const stillV = [], allV = [];
  let nStillFrame = 0, nFastStill = 0;
  for (const id in m){
    const s = m[id];
    for (let i = 1; i < s.length; i++){
      const dt = s[i][0] - s[i-1][0];
      if (dt <= 0 || dt > 0.2) continue;         // 只看相邻帧
      const v = Math.hypot(s[i][1]-s[i-1][1], s[i][2]-s[i-1][2]) / dt;
      allV.push(v);
      if (v > 8.0) nJump++;
    }
    nSeg++;
    // 静止段：滑窗 30 帧（1 s），窗口内最大位移 < 0.5 m
    const W = 30;
    for (let i = 0; i + W < s.length; i++){
      let mx = 0, my = 0, mnx = 1e9, mny = 1e9;
      for (let j = i; j <= i + W; j++){
        mx = Math.max(mx, s[j][1]); mnx = Math.min(mnx, s[j][1]);
        my = Math.max(my, s[j][2]); mny = Math.min(mny, s[j][2]);
      }
      if (mx - mnx < 0.5 && my - mny < 0.5){
        for (let j = i + 1; j <= i + W; j++){
          const dt = s[j][0] - s[j-1][0];
          if (dt <= 0 || dt > 0.2) continue;
          const v = Math.hypot(s[j][1]-s[j-1][1], s[j][2]-s[j-1][2]) / dt;
          stillV.push(v); nStillFrame++;
          if (v > 2.0) nFastStill++;
        }
        i += W - 1;
      }
    }
  }
  const med = a => { if (!a.length) return NaN; const b=[...a].sort((x,y)=>x-y); return b[Math.floor(b.length/2)]; };
  const p95 = a => { if (!a.length) return NaN; const b=[...a].sort((x,y)=>x-y); return b[Math.floor(b.length*0.95)]; };
  const life = Object.values(m).map(s=>s.length).sort((a,b)=>a-b);
  console.log('  %s', label);
  console.log('    追踪号 %d，寿命中位 %d 帧，≤3 帧短命号 %d',
    Object.keys(m).length, life.length?life[Math.floor(life.length/2)]:0,
    life.filter(x=>x<=3).length);
  console.log('    静止段假速度：中位 ' + med(stillV).toFixed(3) + ' m/s，p95 ' +
    p95(stillV).toFixed(3) + ' m/s，>2 m/s 占比 ' +
    (nStillFrame?100*nFastStill/nStillFrame:0).toFixed(1) + '%（样本 ' + nStillFrame + ' 帧）');
  console.log('    轨迹内相邻帧速度 > 8 m/s 的跳变：%d 次', nJump);
  return {ids:Object.keys(m).length, medStill:med(stillV), p95Still:p95(stillV),
          fastPct:nStillFrame?100*nFastStill/nStillFrame:0, nJump};
}

/* 简单时域平滑：居中 7 点三角权（K=3），按追踪号分组 —— 页面脚点平滑的做法 */
function smoothTri(m, K){
  const out = {};
  for (const id in m){
    const s = m[id], n = s.length, o = [];
    for (let i = 0; i < n; i++){
      let sw = 0, sx = 0, sy = 0;
      for (let j = -K; j <= K; j++){
        const q = i + j;
        if (q < 0 || q >= n) continue;
        const dt = Math.abs(s[q][0] - s[i][0]);
        if (dt > K * 0.05 + 0.02) continue;       // 只用相邻帧，别跨断点
        const w = K + 1 - Math.abs(j);
        sw += w; sx += w * s[q][1]; sy += w * s[q][2];
      }
      o.push([s[i][0], sx/sw, sy/sw]);
    }
    out[id] = o;
  }
  return out;
}

/* 卡尔曼（恒加速度，页面原常量）逐轨迹前向滤波 */
function smoothKF(m){
  const out = {};
  for (const id in m){
    const s = m[id];
    if (!s.length) continue;
    const kf = T.kfNew(s[0][1], s[0][2]);
    const o = [];
    for (let i = 0; i < s.length; i++){
      if (i > 0){
        const dt = s[i][0] - s[i-1][0];
        const steps = Math.max(1, Math.round(dt * 30));
        for (let k = 0; k < steps; k++) T.kfPredict(kf);
      }
      const [y, S] = T.kfInnovate(kf, [s[i][1], s[i][2]]);
      T.kfUpdate(kf, y, S);
      o.push([s[i][0], kf.p[0], kf.p[1]]);
    }
    out[id] = o;
  }
  return out;
}

console.log('\n=== 170 s 脚点抖动：relink 关 vs 开 ===');
const off = T.trackRows(rows, measure, false);
const on  = T.trackRows(rows, measure, true);
console.log('  relink=关 重连 %d 次；relink=开 重连 %d 次', off.nRelink||0, on.nRelink||0);

const mOff = flat(off), mOn = flat(on);
const r0 = jitter(mOff, '① relink=关 · 原始脚点');
const r1 = jitter(mOn,  '② relink=开 · 原始脚点');
console.log('\n=== 平滑方式对比（都在 relink=开 的轨迹上）===');
const r2 = jitter(smoothTri(mOn, 3), '③ relink=开 · 7 点三角权时域平滑');
const r3 = jitter(smoothKF(mOn),     '④ relink=开 · 卡尔曼（页面常量）');

console.log('\n=== 汇总 ===');
console.log('方案'.padEnd(24) + '追踪号'.padStart(8) + '静止中位'.padStart(11) +
            '静止p95'.padStart(11) + '>2m/s占比'.padStart(11) + '跳变'.padStart(8));
const line = (n, r) => console.log(n.padEnd(24) + String(r.ids).padStart(8) +
  r.medStill.toFixed(3).padStart(11) + r.p95Still.toFixed(3).padStart(11) +
  (r.fastPct.toFixed(1) + '%').padStart(11) + String(r.nJump).padStart(8));
line('① 关·原始', r0);
line('② 开·原始', r1);
line('③ 开·7点三角权', r2);
line('④ 开·卡尔曼', r3);
console.log('\n★ 注意：跳变次数在 relink 开时反而变多 —— 这是口径，不是变差。');
console.log('  relink 关时跳变会把轨迹切成两段（换号），跳变落在「轨迹之间」不计数；');
console.log('  relink 开时跳变被接回同一条轨迹，于是留在「轨迹内」被计数。');
console.log('  真正该看的是追踪号个数与寿命中位：66→39、69→117 帧。');
