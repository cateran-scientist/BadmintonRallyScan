/* 诊断：断轨之后「距离够、人也还在，却没配回原号」到底卡在哪一步。
   用 index.html 原函数（_t_extract_js2.py 抽取）跑真实数据，不改生产。
   用法：node _t_diag_gap.cjs ylp640_256 */
const fs = require('fs');
const { trackRows, footPtOf, boxContRatio } = require('./_t_track_extract.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const VAR = process.argv[2] || 'ylp640_256';
const rows = D.people[VAR];

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
          (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const ix = ft[0], iy = ft[1];
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(v => isFinite(v))) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return { f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix, iy, box: b.slice(0, 4) };
};
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/* 每帧的「有效检测」（过了 measure 的才进追踪器） */
const meas = rows.map(([, boxes]) => (boxes || []).map(measure).filter(Boolean));

const t0 = Date.now();
const r = trackRows(rows, measure, true);
console.log(`[${VAR}] 跑完 ${r.tracks.length} 帧，${Date.now() - t0} ms；`
  + `追踪号 ${r.nIds}，退役 ${r.nRetired}，重连 ${r.nRelink}`);

/* ---- 轨迹寿命 ---- */
const life = new Map();
r.tracks.forEach(([t, cur], i) => {
  for (const row of cur) {
    const m = measure(row[4]);
    if (!m) continue;
    const L = life.get(row[0]) || { id: row[0], first: -1, last: -1, n: 0,
      p0: null, p1: null, box0: null, box1: null, m0: null, m1: null };
    L.n++;
    if (L.first < 0) { L.first = i; L.p0 = m.f; L.box0 = m.box; L.m0 = m; }
    L.last = i; L.p1 = m.f; L.box1 = m.box; L.m1 = m;
    life.set(row[0], L);
  }
});
const ids = [...life.values()].sort((a, b) => a.id - b.id);
const lens = ids.map(v => v.n).sort((a, b) => b - a);
console.log(`追踪号 ${ids.length} 个；≤5 帧 ${lens.filter(v => v <= 5).length}；`
  + `寿命中位 ${lens.sort((a, b) => a - b)[Math.floor(lens.length / 2)]} 帧；最长 ${Math.max(...lens)}`);
let nViol = 0;
for (const [, , v] of r.foot) nViol += v;
console.log(`红点合计 ${nViol} 次`);

/* ---- 断后接续（1 秒 / 1 米）---- */
const succ = new Map();
for (const a of ids) {
  if (a.n < 15) continue;              // 短命误检不计（§12.2 口径）
  if (a.last >= rows.length - 1) continue; // 片尾仍在
  let best = null;
  for (const b of ids) {
    if (b.id === a.id || b.n < 15) continue;
    const gap = b.first - a.last;
    if (gap < 1 || gap > 30) continue;
    const d = dist(b.p0, a.p1);
    if (d > 1.0) continue;
    if (!best || gap < best.gap) best = { b, gap, d };
  }
  if (best) succ.set(a.id, best);
}

/* ---- 逐例归因 ---- */
function occLimit(i, box) {              // gapLimitFor 的口径：当前帧有没有框吃掉我的旧框 ≥20%
  for (const m of meas[i]) if (boxContRatio(box, m.box) >= 0.20) return 30;
  return 8;
}
function aliveCheck(i0, f1, box) {       // 旧轨在 f1 那一刻还在 active 里吗
  for (let f = i0 + 1; f <= f1; f++) {
    const lim = occLimit(f, box);
    if (f - i0 > lim) return { alive: false, deadAt: f, lim };
  }
  return { alive: true };
}

const cases = [];
for (const a of ids) {
  const s = succ.get(a.id);
  if (!s) continue;
  const { b, gap, d } = s;
  const chk = aliveCheck(a.last, b.first, a.box1);
  const wr = (b.m0.w + 1) / (a.m1.w + 1);
  const hr = (b.m0.h + 1) / (a.m1.h + 1);
  const sizeOk = wr >= 0.5 && wr <= 2.0 && hr >= 0.5 && hr <= 2.0;
  const gate = 0.40 * Math.min(gap, 3) + 0.05;
  const step = dist(b.p0, a.p1);
  let cause;
  if (!chk.alive) cause = chk.lim >= 30 ? 'dead-30' : 'dead-8';
  else if (!sizeOk) cause = 'sizeOk';
  else if (step > gate) cause = 'dist';
  else cause = 'gate-ok-unpaired';
  cases.push({ a, b, gap, d, step, gate, wr, hr, sizeOk, chk, cause,
               tA: rows[a.last][0], tB: rows[b.first][0] });
}

const byCause = {};
for (const c of cases) byCause[c.cause] = (byCause[c.cause] || 0) + 1;
console.log(`\n断后有接续（1 秒 / 1 米内冒新号）：${cases.length} 例；归因：`,
  JSON.stringify(byCause));

console.log('\n例  #旧→#新  旧末/新首(秒)   gap  步长  门限  宽比  高比  旧轨结局');
for (const c of cases.sort((x, y) => x.gap - y.gap)) {
  const tag = c.cause === 'dead-8' ? `死在第${c.chk.deadAt}帧(上限8)`
    : c.cause === 'dead-30' ? `死在第${c.chk.deadAt}帧(上限30)`
    : c.cause === 'sizeOk' ? '尺寸比卡住'
    : c.cause === 'dist' ? '距离超门' : '门内却没配上';
  console.log(`  #${c.a.id}→#${c.b.id}  ${c.tA.toFixed(2)}/${c.tB.toFixed(2)}  `
    + `${String(c.gap).padStart(3)}  ${c.step.toFixed(2)}  ${c.gate.toFixed(2)}  `
    + `${c.wr.toFixed(2)}  ${c.hr.toFixed(2)}  ${tag}`);
}

/* 旧轨断掉后每帧判到的上限（8 还是 30）——看遮挡判据是不是「一帧不成立就死」 */
console.log('\n断后逐帧上限（第 1 帧起，最多 10 帧；8=普通 30=判为遮挡）');
for (const c of cases.filter(x => x.gap > 8).sort((x, y) => x.gap - y.gap)) {
  const seq = [];
  for (let k = 1; k <= c.gap; k++) seq.push(occLimit(c.a.last + k, c.a.box1));
  console.log(`  #${c.a.id}（断 ${c.gap} 帧）：${seq.join(' ')}`);
}

/* ---- ID 账（对齐 §12.2 的四类） ---- */
let alive = 0, unrelinked = 0, noSucc = 0, shortlived = 0;
for (const a of ids) {
  if (a.n < 15) { shortlived++; continue; }
  if (a.last >= rows.length - 1) { alive++; continue; }
  if (succ.has(a.id)) unrelinked++; else noSucc++;
}
console.log(`\nID 账：存活未断 ${alive}｜★未重连（换号）${unrelinked}｜无后继 ${noSucc}｜`
  + `短命<15帧 ${shortlived}｜合计 ${ids.length}`);

/* ---- 按断帧数分组（对齐任务书 §12.3 的分法） ---- */
const buck = { '1~2': [0, 0], '3~8': [0, 0], '9~30': [0, 0] };
for (const c of cases) {
  const k = c.gap <= 2 ? '1~2' : c.gap <= 8 ? '3~8' : '9~30';
  buck[k][0]++;
  if (c.cause === 'dead-8' || c.cause === 'dead-30') buck[k][1]++;
}
console.log('\n断帧分组：断1~2帧 %d 例（其中旧轨已死 %d）｜断3~8帧 %d 例（死 %d）｜'
  + '断9~30帧 %d 例（死 %d）',
  buck['1~2'][0], buck['1~2'][1], buck['3~8'][0], buck['3~8'][1], buck['9~30'][0], buck['9~30'][1]);
