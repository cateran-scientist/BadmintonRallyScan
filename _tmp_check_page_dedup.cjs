/* 只读自检：把 index.html 里刚改过的去重段抽出来在 node 里跑一遍，
   确认 ① 没有语法错 ② 包含度门槛是严格 >0.5 ③ 躯干缺失走 0.60 规则。
   不改 index.html。 */
const fs = require('fs');
const html = fs.readFileSync('index.html', 'utf8');
const a = html.indexOf('const DEDUP_CMIN');
const b = html.indexOf('/* 候选脚点：两踝可信');
if (a < 0 || b < 0){ console.log('抽不出代码段', a, b); process.exit(1); }
const src = html.slice(a, b);
const mod = new Function(src + '\nreturn {poseTorso, poseSkelSame, dedupPoseFrame, DEDUP_CONT, NT_CONT, DEDUP_TRANS, DEDUP_SHAPE, DEDUP_CMIN};')();
console.log('常量：DEDUP_CONT=%s NT_CONT=%s TRANS=%s SHAPE=%s CMIN=%s',
  mod.DEDUP_CONT, mod.NT_CONT, mod.DEDUP_TRANS, mod.DEDUP_SHAPE, mod.DEDUP_CMIN);

const W = 640, H = 360;
/* 造一个人：躯干中心 (cx,cy) px、躯干长 L px，其余关键点按躯干长铺开 */
function person(bboxPx, cx, cy, L, score, conf = 0.9){
  /* 页面里 bbox 是归一化 0~1（poseSkelSame 会 ×360 换回像素），这里按 px 写再换算 */
  const bbox = [bboxPx[0] / W, bboxPx[1] / H, bboxPx[2] / W, bboxPx[3] / H];
  const kp = [];
  for (let j = 0; j < 17; j++) kp.push([(cx + (j - 8) * L * 0.1) / W, (cy + (j - 8) * L * 0.2) / H, conf]);
  kp[5] = [(cx - L * 0.3) / W, (cy - L / 2) / H, conf];
  kp[6] = [(cx + L * 0.3) / W, (cy - L / 2) / H, conf];
  kp[11] = [(cx - L * 0.2) / W, (cy + L / 2) / H, conf];
  kp[12] = [(cx + L * 0.2) / W, (cy + L / 2) / H, conf];
  return {bbox, score, kpts: kp};
}
/* 躯干算不出：把髋的置信度打掉 */
function noTorso(p){ p.kpts[11][2] = 0.05; p.kpts[12][2] = 0.05; return p; }

const show = (nm, r) => console.log('%s → 留 %d 杀 %d（无躯干杀 %d / 留 %d）',
  nm, r.keep.length, r.killed.length, r.nNoTorso, r.nNoTorsoKeep);

// ① 同一人双框：包含度 ~0.9、同一躯干 → 低分那个应被杀
{
  const big = person([100, 100, 160, 220], 130, 160, 60, 0.9);
  const small = person([105, 105, 150, 200], 130, 160, 60, 0.5);
  show('同一人双框（包含度≈0.87）', mod.dedupPoseFrame([big, small]));
}
// ② 异人：躯干中心差得远 → 都留
{
  const p1 = person([100, 100, 160, 220], 130, 160, 60, 0.9);
  const p2 = person([105, 105, 150, 200], 180, 160, 60, 0.5);
  show('异人（躯干中心差 50px）', mod.dedupPoseFrame([p1, p2]));
}
// ③ 包含度正好 0.5 → 不比骨架（README 是「>0.5」，严格大于）
{
  const big = person([100, 100, 200, 200], 150, 150, 60, 0.9);     // 100×100
  const small = person([175, 100, 225, 150], 150, 150, 60, 0.5);  // 50×50，交叠 25×50 = 面积比正好 0.5
  const r = mod.dedupPoseFrame([big, small]);
  console.log('包含度正好 0.5 → 留 %d 杀 %d（严格大于 ⇒ 应都留）', r.keep.length, r.killed.length);
  const r2 = mod.dedupPoseFrame([big, person([174, 100, 224, 150], 150, 150, 60, 0.5)]); // 0.52
  console.log('包含度 0.52 → 留 %d 杀 %d（应杀 1）', r2.keep.length, r2.killed.length);
}
// ④ 躯干算不出 + 包含度 0.95 → 丢
{
  const big = person([100, 100, 160, 220], 130, 160, 60, 0.9);
  const small = noTorso(person([104, 104, 150, 196], 130, 160, 60, 0.5));
  show('无躯干 + 包含度≈0.93', mod.dedupPoseFrame([big, small]));
}
// ⑤ 躯干算不出 + 包含度 0.2 → 留
{
  const big = person([100, 100, 160, 220], 130, 160, 60, 0.9);
  const other = noTorso(person([150, 100, 200, 180], 175, 140, 50, 0.5));
  show('无躯干 + 包含度≈0.2', mod.dedupPoseFrame([big, other]));
}
// ⑥ 只有一个框 → 直接留
{
  const p = noTorso(person([100, 100, 160, 220], 130, 160, 60, 0.9));
  show('单框（无躯干）', mod.dedupPoseFrame([p]));
}
