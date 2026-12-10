const fs=require('fs');
const D=JSON.parse(fs.readFileSync('pose_exp_results.json','utf8'));
const rows=D.people['ylp640_256'];
function skelAgree(a,b){
  const ka=a.kpts,kb=b.kpts;
  if(!ka||!kb||ka.length<17||kb.length<17) return -1;
  const H=Math.max((a.bbox[3]-a.bbox[1])*360,(b.bbox[3]-b.bbox[1])*360);
  let shared=0,agree=0;
  for(let j=0;j<17;j++){
    if(!(ka[j][2]>=0.4)||!(kb[j][2]>=0.4)) continue;
    shared++;
    const d=Math.hypot((ka[j][0]-kb[j][0])*640,(ka[j][1]-kb[j][1])*360);
    if(d<=0.05*H) agree++;
  }
  if(shared<4) return -1;
  return agree/shared;
}
const ds=rows[1279][1];
console.log('帧 1279 框数',ds.length);
for(let i=0;i<ds.length;i++)for(let j=i+1;j<ds.length;j++){
  console.log(i,j,'score',ds[i].score.toFixed(2),ds[j].score.toFixed(2),'skel',skelAgree(ds[i],ds[j]).toFixed?.(2) ?? skelAgree(ds[i],ds[j]));
}
