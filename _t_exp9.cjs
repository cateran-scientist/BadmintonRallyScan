/* 留出验证 · 多方案版：前 2:00 选、后 0:50 只验。
   断点口径 = 含「没拿到号的帧」（chain 中断了就是中断，不管是因为没开号还是换了号），
   这样出生门的代价（吃掉若干帧）不会被漏算。
   用法：node _t_exp9.cjs
*/
const fs = require('fs');
const src0 = fs.readFileSync('_t_track_extract.js', 'utf8').replace(/\r\n/g, '\n');

function build(cfg){
  let s = src0;
  const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
  const A5 = 'cur.push([tr.id, it.ix, it.iy, false, it.p]);';
  const A7 = 'tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;';
  const A8 = 'link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;';
  for (const a of [A4, A5, A7, A8]) if (!s.includes(a)) throw new Error('anchor missing: ' + a);

  if (cfg.birthMin > 0){
    s = s.replace(A4, `if (it.p.score == null || it.p.score < CFG.birthMin) continue;
      ${A4}`);
  }
  if (cfg.confirmK > 1){
    s = s.replace(A4, A4.replace('nextId++', '-1') + ' hits: 1,');
    s = s.replace(A5, 'if (tr.id > 0) ' + A5);
    s = s.replace(A7, A7 + `
        tr.hits = (tr.hits || 1) + 1;
        if (tr.id < 0 && tr.hits >= CFG.confirmK) tr.id = nextId++;`);
    s = s.replace(A8, A8 + `
        link.hits = (link.hits || 1) + 1;
        if (link.id < 0 && link.hits >= CFG.confirmK) link.id = nextId++;`);
  }
  const p = './_t_track_exp9.js';
  fs.writeFileSync(p, s);
  delete require.cache[require.resolve(p)];
  return require(p);
}

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const names = GT.names;
const F = 30, VAR = 'ylp640_256';
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const key = b => b.map(x => x.toFixed(6)).join(',');
const gtMap = GT.frames.map(list => {
  const m = new Map();
  for (const d of list) m.set(key(d.bbox), d.who);
  return m;
});

/* 一次跑，切两段评估（省时间） */
function run(cfg){
  globalThis.CFG = Object.assign({birthMin: 0, confirmK: 1}, cfg);
  const M = build(globalThis.CFG);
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
  const frameIds = [];
  for (const [t, cur] of r.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4] && objIndex.has(e[4])) m[objIndex.get(e[4])] = e[0];
    frameIds[f] = m;
  }
  return {r, frameIds, rowsRaw};
}

function seg(R, f0, f1){
  const {frameIds, rowsRaw} = R;
  const perId = new Map(), perWho = new Map();
  let total = 0, untracked = 0;
  for (let f = f0; f < f1; f++){
    const ids = frameIds[f] || {};
    for (let k = 0; k < rowsRaw[f][1].length; k++){
      const w = gtMap[f].get(key(rowsRaw[f][1][k].bbox));
      if (w == null || w < 0) continue;
      total++;
      const id = ids[k] == null ? null : ids[k];
      if (id == null) untracked++;
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (id == null) continue;
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0});
      const rec = perId.get(id);
      rec.n++; rec.who.set(w, (rec.who.get(w) || 0) + 1);
    }
  }
  let nImpure = 0, nBad = 0;
  for (const [, rec] of perId){
    const ws = [...rec.who.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){ nImpure++; nBad += ws.slice(1).reduce((s, [, n]) => s + n, 0); }
  }
  /* 两个断点口径并报，避免「口径本身定结论」：
     brkRuns（断点a）= 忽略「没号的帧」——最宽松，出生门的代价看不见；
     brkGap （断点b）= 一段连续没号也算一次中断（一段只算一次，不是每帧都算）——
                      最严格，出生门吃掉的帧算成断链。真相在两者之间。 */
  let nSeg = 0, brkRuns = 0, brkGap = 0, b8 = 0, b30 = 0;
  for (const [, seq] of perWho){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let lastF = null, cur = null, cur2 = null, segs = 0;
    for (const s of seq){
      if (s.id == null){ cur2 = null; continue; }         /* 没号 ⇒ 下一帧有号时必开新段 */
      if (s.id !== cur){                                   /* 断点a：只看号变没变 */
        if (cur != null){
          brkRuns++;
          const g = s.f - lastF;
          if (g <= 8) b8++; else if (g <= 30) b30++;
        }
        cur = s.id; ids.add(s.id);
      }
      if (s.id !== cur2){ segs++; cur2 = s.id; }            /* 断点b：含「没号把链断开」 */
      lastF = s.f;
    }
    if (segs > 0) segs--;
    nSeg += ids.size;
    brkGap += segs;
  }
  const brk = brkRuns;
  return {nIds: perId.size, nImpure, nBad, nSeg, brk, brkGap, b8, b30, untracked, total};
}

const VARIANTS = [
  ['基线', {}],
  ['出生≥0.20', {birthMin: 0.20}],
  ['出生≥0.30', {birthMin: 0.30}],
  ['出生≥0.35', {birthMin: 0.35}],
  ['出生≥0.50', {birthMin: 0.50}],
  ['两帧确认', {confirmK: 2}],
  ['0.30+两帧', {birthMin: 0.30, confirmK: 2}],
];
const SEGS = [['前 2:00（选门槛用）', 0, 3600], ['后 0:50（只验不调）', 3600, 5100],
              ['全片 2:50（0~5099）', 0, 5100]];

const all = [];
for (const [nm, cfg] of VARIANTS){
  const R = run(cfg);
  all.push([nm, seg(R, 0, 3600), seg(R, 3600, 5100), seg(R, 0, 5100)]);
  console.log('跑完', nm);
}

const pad = (v, n) => String(v).padStart(n);
for (let si = 0; si < SEGS.length; si++){
  console.log('\n' + SEGS[si][0]);
  console.log('方案            号数 串扰号 串扰帧  段数 断点a 断点b ≤8帧 9~30  未给号/可标帧  覆盖');
  for (const [nm, a, b, c] of all){
    const s = si === 0 ? a : (si === 1 ? b : c);
    console.log(nm.padEnd(14) + pad(s.nIds, 5) + pad(s.nImpure, 6) + pad(s.nBad, 6) +
      pad(s.nSeg, 6) + pad(s.brk, 6) + pad(s.brkGap, 6) + pad(s.b8, 5) + pad(s.b30, 5) +
      '   ' + pad(s.untracked, 6) + '/' + s.total + pad(((1 - s.untracked / s.total) * 100).toFixed(1) + '%', 9));
  }
}
