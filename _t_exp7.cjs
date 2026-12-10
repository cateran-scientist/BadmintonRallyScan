/* v7：事后合并幽灵轨（不改关联、不动门限、不改编号）
   规则：一条「短命/低分」轨，如果它的每一帧都落在另一条长轨的「空档」里，
        且在该时刻离那条长轨 ≤ D，就并进那条长轨（帧归属转移，长轨编号不变）。
   关键：不改追踪过程，存活号的编号完全不变 ⇒ 人标不用重编。
   用法：node _t_exp7.cjs
*/
const fs = require('fs');

const src0 = fs.readFileSync('_t_track_extract.js', 'utf8').replace(/\r\n/g, '\n');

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

const M = require('./_t_track_extract.js');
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

const base = M.trackRows(rows, measure, true);

/* 帧 → [{id, detObj, pos, score}] */
const perFrame = [];
for (const [t, cur] of base.tracks){
  const f = Math.round(t * F);
  const arr = [];
  for (const e of cur){
    const k = objIndex.get(e[4]);
    if (k == null) continue;
    const m = measure(e[4]);
    arr.push({id: e[0], k, pos: m ? m.f : null, score: e[4].score});
  }
  perFrame[f] = arr;
}
/* 每个号的帧序列 */
const trk = new Map();
for (let f = 0; f < perFrame.length; f++){
  for (const a of perFrame[f] || []){
    if (!trk.has(a.id)) trk.set(a.id, []);
    trk.get(a.id).push({f, pos: a.pos, score: a.score, k: a.k});
  }
}

function posAt(seq, f){
  /* 该号在 f 附近的位置：先找同帧，再找最近的前后帧（冻结） */
  let best = null, bd = 1e9;
  for (const s of seq){
    const d = Math.abs(s.f - f);
    if (d < bd){ bd = d; best = s; }
    if (bd === 0) break;
  }
  return best && best.pos ? best.pos : null;
}

function postMerge(DIST, maxLife, maxScore, sharedTol){
  const order = [...trk.entries()].sort((a, b) => b[1].length - a[1].length);
  const owner = new Map();               // id -> 主号
  const merged = [];
  for (let i = 0; i < order.length; i++){
    const [idB, seqB] = order[i];
    if (owner.has(idB)) continue;
    const lifeB = seqB.length;
    const medB = seqB.map(s => s.score).sort((a, b) => a - b)[Math.floor(seqB.length / 2)];
    if (lifeB > maxLife && medB > maxScore) continue;   // 不是幽灵
    /* 找一个主号：帧不重叠、位置够近 */
    let bestA = null, bestD = 1e9;
    for (let j = 0; j < order.length; j++){
      if (i === j) continue;
      const [idA, seqA] = order[j];
      if (owner.get(idA) === idB) continue;
      if (seqA.length <= lifeB) continue;
      const framesA = new Set(seqA.map(s => s.f));
      let shared = 0, sum = 0, far = 0;
      for (const s of seqB){
        if (framesA.has(s.f)){ shared++; continue; }
        const pa = posAt(seqA, s.f);
        if (!pa || !s.pos){ far++; continue; }
        const d = Math.hypot(pa[0] - s.pos[0], pa[1] - s.pos[1]);
        sum += d;
        if (d > DIST) far++;
      }
      if (shared > sharedTol) continue;
      if (far > 0) continue;                 // 只要有一帧远处就不并
      const mean = sum / Math.max(1, (seqB.length - shared - far));
      if (mean < bestD){ bestD = mean; bestA = idA; }
    }
    if (bestA){
      owner.set(idB, bestA);
      merged.push([idB, bestA, lifeB, bestD]);
    }
  }
  return {owner, merged};
}

function evaluate(owner){
  const perId = new Map(), perWho = new Map();
  for (let f = 0; f < perFrame.length; f++){
    for (const a of perFrame[f] || []){
      const w = gtMap[f].get(key(rowsRaw[f][1][a.k].bbox));
      if (w == null || w < 0) continue;
      const id = owner.get(a.id) || a.id;
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0});
      const rec = perId.get(id);
      rec.n++; rec.who.set(w, (rec.who.get(w) || 0) + 1);
    }
  }
  let nImpure = 0, nBadFrames = 0;
  const impure = [];
  for (const [id, rec] of perId){
    const ws = [...rec.who.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){
      nImpure++;
      nBadFrames += ws.slice(1).reduce((s, [, n]) => s + n, 0);
      impure.push(`${id}(${names[ws[0][0]]}${ws[0][1]}+${ws.slice(1).map(([w, n]) => names[w] + n).join('、')})`);
    }
  }
  let nSeg = 0, b8 = 0, b30 = 0, bfar = 0, nBreak = 0;
  const perPerson = [];
  for (const [w, seq] of perWho){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let prev = null, brk = 0, x8 = 0, x30 = 0, xf = 0;
    const runs = [];
    let runLen = 0, runId = null, lastSeen = null;
    for (const s of seq){
      if (runId === s.id && lastSeen != null && s.f - lastSeen <= 3) runLen += s.f - lastSeen;
      else { if (runId != null) runs.push(runLen); runLen = 1; runId = s.id; }
      lastSeen = s.f;
      if (!prev || s.id !== prev.id){
        if (prev){
          const gap = s.f - prev.f;
          brk++;
          if (gap <= 8) x8++; else if (gap <= 30) x30++; else xf++;
        }
        ids.add(s.id);
      }
      prev = s;
    }
    runs.push(runLen);
    runs.sort((a, b) => b - a);
    nSeg += ids.size; nBreak += brk; b8 += x8; b30 += x30; bfar += xf;
    perPerson.push([names[w], ids.size, brk, x8, x30, xf, runs[0] || 0,
      Math.round(runs.reduce((a, b) => a + b, 0) / runs.length)]);
  }
  perPerson.sort((a, b) => b[2] - a[2]);
  const nShort = [...perId.values()].filter(rec => rec.n <= 5).length;
  return {nIds: perId.size, nImpure, nBadFrames, impure, nSeg, nBreak, b8, b30, bfar, perPerson, nShort};
}

const CASES = [
  ['基线（不合并）', null],
  ['并短命号 ≤10帧, D=1.0', {DIST: 1.0, maxLife: 10, maxScore: 0.45, sharedTol: 0}],
  ['并短命号 ≤10帧, D=2.0', {DIST: 2.0, maxLife: 10, maxScore: 0.45, sharedTol: 0}],
  ['并 ≤20帧 或 低分, D=1.0', {DIST: 1.0, maxLife: 20, maxScore: 0.40, sharedTol: 0}],
  ['并 ≤20帧 或 低分, D=2.0', {DIST: 2.0, maxLife: 20, maxScore: 0.40, sharedTol: 0}],
];

const out = [];
for (const [nm, cfg] of CASES){
  const owner = cfg ? postMerge(cfg.DIST, cfg.maxLife, cfg.maxScore, cfg.sharedTol).owner : new Map();
  const s = evaluate(owner);
  const nm2 = postMergeCfg(cfg);
  out.push([nm, s, nm2]);
  console.log('跑完', nm, '→ 号', s.nIds, '串扰', s.nImpure + '/' + s.nBadFrames, '断点', s.nBreak);
}
function postMergeCfg(cfg){
  if (!cfg) return [];
  const r = postMerge(cfg.DIST, cfg.maxLife, cfg.maxScore, cfg.sharedTol);
  return r.merged;
}
const pad = (v, n) => String(v).padStart(n);
console.log('\n变体                        号数 串扰号 串扰帧 ≤5帧 段数 断点 ≤8 9~30 >30 合并数');
for (const [nm, s, mg] of out){
  console.log(nm.padEnd(26) + pad(s.nIds, 5) + pad(s.nImpure, 6) + pad(s.nBadFrames, 6) +
    pad(s.nShort, 5) + pad(s.nSeg, 5) + pad(s.nBreak, 5) + pad(s.b8, 4) + pad(s.b30, 4) +
    pad(s.bfar, 4) + pad(mg.length, 6));
}
console.log('\n逐人（号数/断点/≤8/9~30/>30/最长段/平均段）：');
for (const [nm, s] of out){
  console.log(' ' + nm.padEnd(25) + s.perPerson.map(p =>
    `${p[0]} ${p[1]}/${p[2]}/${p[3]}/${p[4]}/${p[5]}/${Math.round(p[6])}/${p[7]}`).join('  '));
}
console.log('\n串扰明细：');
for (const [nm, s] of out) console.log(' ' + nm.padEnd(25) + (s.impure.length ? s.impure.join(' ') : '无'));
console.log('\n合并明细（最后两档）：');
for (const [nm, s, mg] of out.slice(-2)){
  console.log(' ' + nm + '：' + mg.slice(0, 25).map(x => `#${x[0]}→#${x[1]}(${x[2]}帧,d=${x[3].toFixed(2)})`).join(' '));
}
