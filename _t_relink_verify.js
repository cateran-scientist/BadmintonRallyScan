/* 验证 index.html 里改过的 trackRows（relink=true）：
   用页面原函数跑真实数据，对比 relink 关/开两种结果。 */
const fs = require('fs');
const path = require('path');
const ROOT = 'P:/tracknet';

// 从 index.html 抽出需要的原函数（与 _t_extract_js 同一做法）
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
// 卡尔曼常量：逐字照抄 index.html 1767-1774（第一版硬编码错了，结论作废重跑）
parts.push('const KF_F = [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]];');
parts.push('const KF_FT = [[1, 0, 0], [1, 1, 0], [0.5, 1, 1]];');
parts.push('const KF_Q = (() => { const q = 1e-7; return [[q/20, q/8, q/6],[q/8, q/3, q/2],[q/6, q/2, q]]; })();');
parts.push('const KF_R = 0.12 * 0.12;');
parts.push('const KF_VMAX = 12 / 30, KF_AMAX = 5.5 / (30 * 30);');
parts.push('function mat3mul(a,b){const r=[[0,0,0],[0,0,0],[0,0,0]];for(let i=0;i<3;i++)for(let j=0;j<3;j++)for(let k=0;k<3;k++)r[i][j]+=a[i][k]*b[k][j];return r;}');
parts.push('module.exports = {trackRows, courtEdgeDist, RELINK_JUMP_MAX, RELINK_VMAX};');
fs.writeFileSync(path.join(ROOT, '_t_track_extract2.js'), parts.join('\n\n'), 'utf8');

const T = require(path.join(ROOT, '_t_track_extract2.js'));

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

// 脚点 v3（与页面 footPtOf 同口径）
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

function stats(r, label){
  const life = {}; let nDet = 0;
  for (const [t, cur] of r.tracks) for (const e of cur){ life[e[0]] = (life[e[0]]||0)+1; nDet++; }
  const v = Object.values(life).sort((a,b)=>a-b);
  const med = v.length ? v[Math.floor(v.length/2)] : 0;
  console.log('  %s：追踪号 %d 个，检测 %d，寿命中位 %d 帧，≤3 帧短命号 %d 个，重连 %d 次',
    label, Object.keys(life).length, nDet, med, v.filter(x=>x<=3).length, r.nRelink||0);
  return {ids: Object.keys(life).length, life, nDet};
}

const off = T.trackRows(rows, measure, false);
const on  = T.trackRows(rows, measure, true);
console.log('\n=== relink 关 vs 开 ===');
const a = stats(off, 'relink=关');
const b = stats(on,  'relink=开');
console.log('  追踪号 %d → %d（合并掉 %d 个）', a.ids, b.ids, a.ids - b.ids);

// 检查同一帧内有没有重复追踪号
let dup = 0;
for (const [t, cur] of on.tracks){
  const s = new Set(); for (const e of cur){ if (s.has(e[0])) dup++; s.add(e[0]); }
}
console.log('  ★ 同一帧内重复追踪号：%d 次（必须为 0）', dup);

// 353/354 那例
const fmt = t => Math.floor(t/60) + ':' + (t - 60*Math.floor(t/60)).toFixed(2).padStart(5,'0');
console.log('\n=== 0:11.73~0:11.90 的追踪号 ===');
for (const [t, cur] of on.tracks){
  if (t > 11.70 && t < 11.92) console.log('  ' + fmt(t) + '  ' + cur.map(e=>'#'+e[0]).join(' '));
}
console.log('  （relink=关 时应为 #8 → #11 换号）');
for (const [t, cur] of off.tracks){
  if (t > 11.70 && t < 11.92) console.log('  关 ' + fmt(t) + '  ' + cur.map(e=>'#'+e[0]).join(' '));
}
