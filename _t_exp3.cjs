/* 追踪改法的离线对照 v3：加「人均段数 / 最长连续段 / 未给号帧」，避免只靠断点数自欺。
   用法：node _t_exp3.cjs
*/
const fs = require('fs');

const src0 = fs.readFileSync('_t_track_extract.js', 'utf8');

function build(cfg){
  let s = src0;
  const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
  const A5 = 'cur.push([tr.id, it.ix, it.iy, false, it.p]);';
  const A6 = 'if (step > MAX_STEP * gl + 0.05 || !sizeOk){';
  const A7 = 'tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;';
  const A8 = 'link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;';
  for (const a of [A4, A5, A6, A7, A8]) if (!s.includes(a)) throw new Error('anchor missing');
  s = s.replace(A6, 'if (step > MAX_STEP * gl * CFG.gateK + CFG.gateAdd || !sizeOk){');
  s = s.replace(A7, A7 + `
        tr.hits = (tr.hits || 1) + 1;
        if (tr.id < 0 && tr.hits >= CFG.confirmK) tr.id = nextId++;`);
  s = s.replace(A8, A8 + `
        link.hits = (link.hits || 1) + 1;
        if (link.id < 0 && link.hits >= CFG.confirmK) link.id = nextId++;`);
  s = s.replace(A4, `if (CFG.birthMin > 0 && (it.p.score == null || it.p.score < CFG.birthMin)) continue;
      const tr = {id: (CFG.confirmK > 1 ? -1 : nextId++), hits: 1, kf: kfNew(it.f[0], it.f[1]), z: it.f,`);
  s = s.replace(A5, 'if (tr.id > 0) cur.push([tr.id, it.ix, it.iy, false, it.p]);');
  const p = './_t_track_exp3.js';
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

function run(cfg){
  globalThis.CFG = Object.assign({birthMin: 0, confirmK: 1, gateK: 1, gateAdd: 0.05}, cfg);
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

function evaluate(cfg){
  const {r, frameIds, rowsRaw} = run(cfg);
  const perId = new Map();
  const perWho = new Map();          // who -> [{f,id|null}]
  for (let f = 0; f < rowsRaw.length; f++){
    const ids = frameIds[f] || {};
    for (let k = 0; k < rowsRaw[f][1].length; k++){
      const w = gtMap[f].get(key(rowsRaw[f][1][k].bbox));
      if (w == null || w < 0) continue;
      const id = ids[k] == null ? null : ids[k];
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (id == null) continue;
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0, f0: f, f1: f});
      const rec = perId.get(id);
      rec.n++; rec.f0 = Math.min(rec.f0, f); rec.f1 = Math.max(rec.f1, f);
      rec.who.set(w, (rec.who.get(w) || 0) + 1);
    }
  }
  let nImpure = 0, nBadFrames = 0;
  const impure = [];
  for (const [id, rec] of perId){
    const ws = [...rec.who.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){
      nImpure++;
      const bad = ws.slice(1).reduce((s, [, n]) => s + n, 0);
      nBadFrames += bad;
      impure.push(`${id}(${names[ws[0][0]]}${ws[0][1]}+${ws.slice(1).map(([w, n]) => names[w] + n).join('、')})`);
    }
  }
  let nSeg = 0, b8 = 0, b30 = 0, bfar = 0, nBreak = 0, untracked = 0, total = 0;
  const perPerson = [];
  for (const [w, seq] of perWho){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let prev = null, brk = 0, x8 = 0, x30 = 0, xf = 0, un = 0;
    const runs = [];
    let runStart = null, runId = null, runLen = 0, lastSeen = null;
    for (const s of seq){
      total++;
      if (s.id == null){ un++; untracked++; }
      /* 段 = 同一个号、且帧连续（允许 1~2 帧漏检不算断） */
      if (s.id != null){
        if (runId === s.id && lastSeen != null && s.f - lastSeen <= 3){
          runLen += s.f - lastSeen;
        } else {
          if (runId != null) runs.push(runLen);
          runStart = s.f; runLen = 1; runId = s.id;
        }
        lastSeen = s.f;
      }
      if (!prev || s.id !== prev.id){
        if (prev){
          const gap = s.f - prev.f;
          brk++;
          if (gap <= 8) x8++; else if (gap <= 30) x30++; else xf++;
        }
        if (s.id != null) ids.add(s.id);
      }
      prev = s;
    }
    if (runId != null) runs.push(runLen);
    runs.sort((a, b) => b - a);
    nSeg += ids.size; nBreak += brk; b8 += x8; b30 += x30; bfar += xf;
    perPerson.push([names[w], ids.size, brk, x8, x30, xf, runs[0] || 0, un,
      runs.length ? runs.reduce((a, b) => a + b, 0) / runs.length : 0]);
  }
  perPerson.sort((a, b) => b[2] - a[2]);
  const nShort = [...perId.values()].filter(rec => rec.n <= 5).length;
  return {nIds: perId.size, nImpure, nBadFrames, impure, nSeg, nBreak, b8, b30, bfar,
          perPerson, nShort, untracked, total, nRelink: r.nRelink};
}

const VARIANTS = [
  ['基线', {}],
  ['出生≥0.20', {birthMin: 0.20}],
  ['出生≥0.30', {birthMin: 0.30}],
  ['出生≥0.35', {birthMin: 0.35}],
  ['出生≥0.40', {birthMin: 0.40}],
  ['出生≥0.50', {birthMin: 0.50}],
  ['两帧确认', {confirmK: 2}],
  ['出生≥0.35+两帧确认', {birthMin: 0.35, confirmK: 2}],
];

const out = [];
for (const [nm, cfg] of VARIANTS){
  const s = evaluate(cfg);
  out.push([nm, s]);
  console.log('跑完', nm, '→ 号', s.nIds, '串扰', s.nImpure, '断点', s.nBreak, '未给号帧', s.untracked);
}
const pad = (v, n) => String(v).padStart(n);
console.log('\n变体                   号数 串扰号 串扰帧 ≤5帧 段数 断点 ≤8 9~30 >30 未给号 最长段(帧) 平均段长');
for (const [nm, s] of out){
  const longest = s.perPerson.reduce((m, p) => Math.max(m, p[6]), 0);
  const avg = s.perPerson.reduce((a, p) => a + p[8], 0) / s.perPerson.length;
  console.log(nm.padEnd(21) + pad(s.nIds, 5) + pad(s.nImpure, 6) + pad(s.nBadFrames, 6) +
    pad(s.nShort, 5) + pad(s.nSeg, 5) + pad(s.nBreak, 5) + pad(s.b8, 4) + pad(s.b30, 4) +
    pad(s.bfar, 4) + pad(s.untracked, 6) + pad(Math.round(longest), 9) + pad(Math.round(avg), 9));
}
console.log('\n逐人（号数/断点/≤8/9~30/>30/最长段/未给号帧/平均段长）：');
for (const [nm, s] of out){
  console.log(' ' + nm.padEnd(20) + s.perPerson.map(p =>
    `${p[0]} ${p[1]}/${p[2]}/${p[3]}/${p[4]}/${p[5]}/${Math.round(p[6])}/${p[7]}/${Math.round(p[8])}`).join('  '));
}
console.log('\n串扰明细：');
for (const [nm, s] of out) console.log(' ' + nm.padEnd(20) + (s.impure.length ? s.impure.join(' ') : '无'));
