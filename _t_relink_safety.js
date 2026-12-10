/* 安全检查：重连有没有把两个不同的人错接成同一条轨迹？
   判据：同一条轨迹内，脚点的地面位置若出现 > 1.2 m 的单帧跳变，说明接错了人。 */
const fs=require('fs'),path=require('path');
const ROOT='P:/tracknet';
const T=require(path.join(ROOT,'_t_track_extract2.js'));
const st=JSON.parse(fs.readFileSync(path.join(ROOT,'app_state.json'),'utf8'));
const KEY=Object.keys(st).find(k=>k.indexOf('annot.mp4')>=0);
const cd=st[KEY].court;
const le=l=>{const[x1,y1]=l.p1,[x2,y2]=l.p2;return[y2-y1,x1-x2,x2*y1-x1*y2];};
const ci=(a,b)=>{const[a1,b1,c1]=le(a),[a2,b2,c2]=le(b);const d=a1*b2-a2*b1;return[(b1*c2-b2*c1)/d,(c1*a2-c2*a1)/d];};
const by=t=>cd.lines.filter(l=>l.type===t).sort((a,b)=>Math.hypot(b.p2[0]-b.p1[0],b.p2[1]-b.p1[1])-Math.hypot(a.p2[0]-a.p1[0],a.p2[1]-a.p1[1]))[0];
const court=[ci(by('near'),by('left')),ci(by('near'),by('right')),ci(by('far'),by('right')),ci(by('far'),by('left'))];
function sl(A,b){const n=b.length;for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(A[r][i])>Math.abs(A[p][i]))p=r;
if(Math.abs(A[p][i])<1e-12)return null;[A[i],A[p]]=[A[p],A[i]];[b[i],b[p]]=[b[p],b[i]];const d=A[i][i];
for(let c=i;c<n;c++)A[i][c]/=d;b[i]/=d;for(let r=0;r<n;r++){if(r===i)continue;const f=A[r][i];if(!f)continue;
for(let c=i;c<n;c++)A[r][c]-=f*A[i][c];b[r]-=f*b[i];}}return b;}
function hfp(s,d){const A=[],b=[];for(let i=0;i<4;i++){const[x,y]=s[i],[u,v]=d[i];
A.push([x,y,1,0,0,0,-x*u,-y*u]);b.push(u);A.push([0,0,0,x,y,1,-x*v,-y*v]);b.push(v);}
const h=sl(A,b);return h?[[h[0],h[1],h[2]],[h[3],h[4],h[5]],[h[6],h[7],1]]:null;}
function iv(H){const a=H[0][0],b=H[0][1],c=H[0][2],d=H[1][0],e=H[1][1],f=H[1][2],g=H[2][0],h=H[2][1],i=H[2][2];
const A=e*i-f*h,B=-(d*i-f*g),C=d*h-e*g;const det=a*A+b*B+c*C;const id=1/det;
return[[A*id,-(b*i-c*h)*id,(b*f-c*e)*id],[B*id,(a*i-c*g)*id,-(a*f-c*d)*id],[C*id,-(a*h-b*g)*id,(a*e-b*d)*id]];}
const ap=(H,x,y)=>{const d=H[2][0]*x+H[2][1]*y+H[2][2];return[(H[0][0]*x+H[0][1]*y+H[0][2])/d,(H[1][0]*x+H[1][1]*y+H[1][2])/d];};
const Hi=iv(hfp([[0,0],[6.10,0],[6.10,13.40],[0,13.40]],court));
function footPtOf(p){const b=p&&p.bbox;if(!b||b.length<4)return null;const k=p.kpts||[];
const ok=i=>k[i]&&k[i][2]>=0.2;const xs=[];for(const i of[5,6,11,12])if(ok(i))xs.push(k[i][0]);
const x=xs.length?xs.reduce((a,c)=>a+c,0)/xs.length:(b[0]+b[2])/2;let y=b[3];
if(ok(15)&&ok(16))y=b[3]-Math.abs(k[15][1]-k[16][1])/2;return[x,y];}
const VAR=process.argv[2]||'ylp640_256';
const d=JSON.parse(fs.readFileSync(path.join(ROOT,'pose_exp_results.json'),'utf8'));
const rows=d.people[VAR];
const measure=p=>{const b=p&&p.bbox;if(!b||b.length<4)return null;
const ft=footPtOf(p)||[(b[0]+b[2])/2,b[3]];const q=ap(Hi,ft[0],ft[1]);
if(!q||!isFinite(q[0])||!isFinite(q[1]))return null;
if(q[0]<-12||q[0]>18||q[1]<-12||q[1]>26)return null;
return{f:q,w:(b[2]-b[0])*640,h:(b[3]-b[1])*360,ix:ft[0],iy:ft[1],box:[b[0],b[1],b[2],b[3]]};};
function jumps(r,label){
  const seq={};
  for(const[t,cur]of r.tracks)for(const e of cur){
    const g=ap(Hi,e[1],e[2]); if(!seq[e[0]])seq[e[0]]=[]; seq[e[0]].push([t,g]);
  }
  let big=0,mx=0,ex=[];
  for(const id in seq){const s=seq[id];
    for(let i=1;i<s.length;i++){const dt=s[i][0]-s[i-1][0]; if(dt>1.5/30)continue;
      const dd=Math.hypot(s[i][1][0]-s[i-1][1][0],s[i][1][1]-s[i-1][1][1]);
      if(dd>mx)mx=dd; if(dd>1.2){big++;ex.push([id,s[i][0],dd]);}}}
  console.log('  '+label+'：轨迹内相邻帧跳变 >1.2 m 共 '+big+' 次，最大 '+mx.toFixed(3)+' m');
  ex.sort((a,b)=>b[2]-a[2]);
  for(const e of ex.slice(0,6)) console.log('    #'+e[0]+' @'+e[1].toFixed(2)+'s  '+e[2].toFixed(3)+' m');
  return big;
}
console.log('变体 '+VAR);
const off=T.trackRows(rows,measure,false), on=T.trackRows(rows,measure,true);
const a=jumps(off,'relink=关'), b=jumps(on,'relink=开');
console.log('  → 重连后新增的 >1.2 m 跳变：'+(b-a)+' 次（0 表示没有错接）');
