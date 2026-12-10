/* v6：头锚定重建脚点。
   现象：框被截断时框底停在腰部/腿部，框底当脚点会把地面位置读偏 2~4 米；
        但框顶（头）是稳的（实测 181~182 px 不动）。
   做法：地面门限不过时，若「框顶几乎不动 + 宽度相近 + 新框比旧框矮」，
        用「框顶 + 该轨迹自己的参考框高」重建框底，再换算地面位置；
        **重建后仍要过原来的地面门限**，所以不会把别人并进来。
   用法：node _t_exp6.cjs
*/
const fs = require('fs');

const src0 = fs.readFileSync('_t_track_extract.js', 'utf8').replace(/\r\n/g, '\n');

const COST_OLD = `            if (step > MAX_STEP * gl + 0.05 || !sizeOk){
              C[r][c] = BIG;
            } else {
              const [y, S, d2] = kfInnovate(tr.kf, it.f);
              C[r][c] = Math.sqrt(d2) + 0.2 * step;
              pinfo[r][c] = {step, gap, y, S};
            }`;

const COST_NEW = `            const pass = step <= MAX_STEP * gl * CFG.gateK + CFG.gateAdd && sizeOk;
            let headOk = false;
            if (!pass && CFG.head && tr.box && it.box && it.h < tr.h * CFG.headHr){
              const dTop = Math.abs(it.box[1] - tr.box[1]) * 360;
              const wr = (it.w + 1) / (tr.w + 1);
              if (dTop <= CFG.topTol && wr >= CFG.wrLo && wr <= CFG.wrHi){
                const bot = Math.min(0.999, it.box[1] + tr.h / 360);
                const p2 = Object.assign({}, it.p, {bbox: [it.box[0], it.box[1], it.box[2], bot]});
                const m2 = measureOf(p2);
                if (m2){
                  const s2 = Math.hypot(m2.f[0] - tr.z[0], m2.f[1] - tr.z[1]);
                  if (s2 <= MAX_STEP * gl * CFG.gateK + CFG.gateAdd){
                    headOk = true;
                    pinfo[r][c] = {step: s2, gap, head: true, f: m2.f};
                    C[r][c] = CFG.headCost + 0.2 * s2;
                    globalThis.HEADOK = (globalThis.HEADOK || 0) + 1;
                  }
                }
              }
            }
            if (headOk){
              /* 上面已赋 C */
            } else if (!pass){
              C[r][c] = BIG;
            } else {
              const [y, S, d2] = kfInnovate(tr.kf, it.f);
              C[r][c] = Math.sqrt(d2) + 0.2 * step;
              pinfo[r][c] = {step, gap, y, S};
            }`;

const MATCH_OLD = `        kfUpdate(tr.kf, pc.y, pc.S);
        tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;`;

const MATCH_NEW = `        if (pc.head){
          /* 框是截断的：位置用重建值，宽高保留原来的参考值（别让参考尺寸被截断框带小） */
          tr.kf = kfNew(pc.f[0], pc.f[1]);
          tr.z = pc.f; tr.last = i; tr.box = it.box;
        } else {
          kfUpdate(tr.kf, pc.y, pc.S);
          tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;
        }`;

function build(cfg){
  let s = src0;
  const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
  for (const a of [COST_OLD, MATCH_OLD, A4]) if (!s.includes(a)) throw new Error('anchor missing: ' + a.slice(0, 30));
  s = s.replace(COST_OLD, COST_NEW);
  s = s.replace(MATCH_OLD, MATCH_NEW);
  if (cfg.birthMin > 0){
    s = s.replace(A4, `if (CFG.birthMin > 0 && (it.p.score == null || it.p.score < CFG.birthMin)) continue;
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,`);
  }
  const p = './_t_track_exp6.js';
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
  globalThis.HEADOK = 0;
  globalThis.CFG = Object.assign({birthMin: 0, gateK: 1, gateAdd: 0.05, head: false,
    headHr: 0.9, topTol: 6, wrLo: 0.7, wrHi: 1.4, headCost: 0.35}, cfg);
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
  return {r, frameIds, rowsRaw, headok: globalThis.HEADOK};
}

function evaluate(cfg){
  const {r, frameIds, rowsRaw, headok} = run(cfg);
  const perId = new Map(), perWho = new Map();
  for (let f = 0; f < rowsRaw.length; f++){
    const ids = frameIds[f] || {};
    for (let k = 0; k < rowsRaw[f][1].length; k++){
      const w = gtMap[f].get(key(rowsRaw[f][1][k].bbox));
      if (w == null || w < 0) continue;
      const id = ids[k] == null ? null : ids[k];
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (id == null) continue;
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
  let nSeg = 0, b8 = 0, b30 = 0, bfar = 0, nBreak = 0, untracked = 0;
  const perPerson = [];
  for (const [w, seq] of perWho){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let prev = null, brk = 0, x8 = 0, x30 = 0, xf = 0, un = 0;
    const runs = [];
    let runLen = 0, runId = null, lastSeen = null;
    for (const s of seq){
      if (s.id == null) un++;
      if (s.id != null){
        if (runId === s.id && lastSeen != null && s.f - lastSeen <= 3) runLen += s.f - lastSeen;
        else { if (runId != null) runs.push(runLen); runLen = 1; runId = s.id; }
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
    nSeg += ids.size; nBreak += brk; b8 += x8; b30 += x30; bfar += xf; untracked += un;
    perPerson.push([names[w], ids.size, brk, x8, x30, xf, runs[0] || 0, un,
      runs.length ? Math.round(runs.reduce((a, b) => a + b, 0) / runs.length) : 0]);
  }
  perPerson.sort((a, b) => b[2] - a[2]);
  const nShort = [...perId.values()].filter(rec => rec.n <= 5).length;
  return {nIds: perId.size, nImpure, nBadFrames, impure, nSeg, nBreak, b8, b30, bfar,
          perPerson, nShort, untracked, headok, nRelink: r.nRelink};
}

const VARIANTS = [
  ['基线', {}],
  ['头锚定 6px', {head: true, topTol: 6}],
  ['头锚定 10px', {head: true, topTol: 10}],
  ['头锚定 6px+出生0.30', {head: true, topTol: 6, birthMin: 0.30}],
  ['头锚定 10px+出生0.30', {head: true, topTol: 10, birthMin: 0.30}],
];

const out = [];
for (const [nm, cfg] of VARIANTS){
  const s = evaluate(cfg);
  out.push([nm, s]);
  console.log('跑完', nm, '→ 号', s.nIds, '串扰', s.nImpure + '/' + s.nBadFrames, '断点', s.nBreak, '头锚定生效', s.headok);
}
const pad = (v, n) => String(v).padStart(n);
console.log('\n变体                       号数 串扰号 串扰帧 ≤5帧 段数 断点 ≤8 9~30 >30 未给号 最长段 平均段');
for (const [nm, s] of out){
  const longest = s.perPerson.reduce((m, p) => Math.max(m, p[6]), 0);
  const avg = Math.round(s.perPerson.reduce((a, p) => a + p[8], 0) / s.perPerson.length);
  console.log(nm.padEnd(25) + pad(s.nIds, 5) + pad(s.nImpure, 6) + pad(s.nBadFrames, 6) +
    pad(s.nShort, 5) + pad(s.nSeg, 5) + pad(s.nBreak, 5) + pad(s.b8, 4) + pad(s.b30, 4) +
    pad(s.bfar, 4) + pad(s.untracked, 6) + pad(Math.round(longest), 7) + pad(avg, 7));
}
console.log('\n逐人（号数/断点/≤8/9~30/>30/最长段/未给号/平均段）：');
for (const [nm, s] of out){
  console.log(' ' + nm.padEnd(24) + s.perPerson.map(p =>
    `${p[0]} ${p[1]}/${p[2]}/${p[3]}/${p[4]}/${p[5]}/${Math.round(p[6])}/${p[7]}/${p[8]}`).join('  '));
}
console.log('\n串扰明细：');
for (const [nm, s] of out) console.log(' ' + nm.padEnd(24) + (s.impure.length ? s.impure.join(' ') : '无'));
