/* 串扰（一个号中途换人）逐例还原：这个号在哪些帧归 A、哪些帧归 B，
   换人那一刻两条轨迹各自在哪、隔多远、当时分数多少。
   用法：node _t_sw.cjs [出生分数] [--all]
*/
const fs = require('fs');

const BIRTH = process.argv[2] && !process.argv[2].startsWith('--') ? parseFloat(process.argv[2]) : 0.30;

/* 复用 _t_exp2 的构建方式，但只跑一个变体 */
const src0 = fs.readFileSync('_t_track_extract.js', 'utf8');
const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
let s = src0.replace(A4, `if (CFG.birthMin > 0 && (it.p.score == null || it.p.score < CFG.birthMin)) continue;
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,`);
fs.writeFileSync('_t_track_sw.js', s);
delete require.cache[require.resolve('./_t_track_sw.js')];
const M = require('./_t_track_sw.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const names = GT.names;
const F = 30, VAR = 'ylp640_256';
globalThis.CFG = {birthMin: BIRTH};

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const rowsRaw = D.people[VAR];
const rows = rowsRaw.map(r => [r[0], r[1]]);
const objIndex = new Map();
rows.forEach((row, f) => row[1].forEach((p, k) => objIndex.set(p, k)));
const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = M.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q0 = applyH(HI.Hg, ft[0] * 640, ft[1] * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(isFinite)) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], box: b.slice(0, 4)};
};
const r = M.trackRows(rows, measure, true);

const key = b => b.map(x => x.toFixed(6)).join(',');
const gtMap = GT.frames.map(list => { const m = new Map(); for (const d of list) m.set(key(d.bbox), d.who); return m; });

/* 帧 → raw → {id, who, pos, score} */
const recs = [];
for (let f = 0; f < rowsRaw.length; f++){
  const m = {};
  for (const [t, cur] of [] ) {}
  recs[f] = [];
}
const frameIds = [];
for (const [t, cur] of r.tracks){
  const f = Math.round(t * F), m = {};
  for (const e of cur) if (e[4] && objIndex.has(e[4])) m[objIndex.get(e[4])] = e[0];
  frameIds[f] = m;
}
for (let f = 0; f < rowsRaw.length; f++){
  const ids = frameIds[f] || {};
  for (let k = 0; k < rowsRaw[f][1].length; k++){
    const p = rowsRaw[f][1][k];
    const who = gtMap[f].get(key(p.bbox));
    const id = ids[k];
    if (id == null) continue;
    const mm = measure(p);
    recs[f].push({id, who, pos: mm ? mm.f : null, score: p.score, k});
  }
}

/* 每个号的人构成 */
const perId = new Map();
for (const row of recs) for (const e of row){
  if (e.who == null || e.who < 0) continue;
  if (!perId.has(e.id)) perId.set(e.id, new Map());
  const m = perId.get(e.id);
  m.set(e.who, (m.get(e.who) || 0) + 1);
}

const bad = [];
for (const [id, m] of perId){
  const ws = [...m.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
  if (ws.length >= 2) bad.push([id, ws]);
}
console.log('出生分数门槛', BIRTH, '| 追踪号', r.nIds, '| 串扰号', bad.length);

for (const [id, ws] of bad.sort((a, b) => a[0] - b[0])){
  console.log(`\n── #${id}：` + ws.map(([w, n]) => `${names[w]} ${n} 帧`).join(' + '));
  const major = ws[0][0];
  /* 找出「不是主身份」的帧区间 */
  const runs = [];
  let cur = null;
  for (let f = 0; f < recs.length; f++){
    const e = (recs[f] || []).find(x => x.id === id);
    if (!e || e.who == null || e.who < 0 || e.who === major){
      if (cur){ runs.push(cur); cur = null; }
      continue;
    }
    if (!cur) cur = {f0: f, f1: f, who: e.who};
    else if (f - cur.f1 <= 1) cur.f1 = f;
    else { runs.push(cur); cur = {f0: f, f1: f, who: e.who}; }
  }
  if (cur) runs.push(cur);
  for (const run of runs){
    console.log(`   归「${names[run.who]}」${run.f0}-${run.f1} 帧（${(run.f0 / F).toFixed(2)}-${(run.f1 / F).toFixed(2)}s，${run.f1 - run.f0 + 1} 帧）`);
    /* 换人前后各 3 帧：两只人在哪、隔多远 */
    for (let f = Math.max(0, run.f0 - 2); f <= Math.min(recs.length - 1, run.f1 + 2); f++){
      const row = recs[f] || [];
      const me = row.find(x => x.id === id);
      if (!me) { console.log(`      ${(f / F).toFixed(2)}s  这个号没检测`); continue; }
      const others = row.filter(x => x.id !== id && x.pos && x.who != null && x.who >= 0);
      const near = others.map(o => ({...o, d: Math.hypot(o.pos[0] - me.pos[0], o.pos[1] - me.pos[1])}))
        .sort((a, b) => a.d - b.d).slice(0, 2);
      const tag = (f >= run.f0 && f <= run.f1) ? '*' : ' ';
      console.log(`     ${tag}${(f / F).toFixed(2)}s #${id} ${me.who >= 0 ? names[me.who] : '未归'} ` +
        `(${me.pos ? me.pos[0].toFixed(2) + ',' + me.pos[1].toFixed(2) : '—'}) s=${me.score.toFixed(2)}` +
        (near.length ? '  近邻 ' + near.map(o => `#${o.id}${names[o.who]}(d=${o.d.toFixed(2)})`).join(' ') : ''));
    }
  }
}
