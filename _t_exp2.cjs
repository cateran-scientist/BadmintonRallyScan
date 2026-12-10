/* 追踪改法的离线对照：同一份数据、同一套评估（人标当真值）。
   只读 index.html；把抽取出来的 trackRows 复制一份再注入开关，不动生产代码。
   用法：node _t_exp2.cjs
*/
const fs = require('fs');

const src0 = fs.readFileSync('_t_track_extract.js', 'utf8');

/* 同一帧两条轨各自配到不同检测 = 两个真人（平行轨抑制的护栏） */
const COMARK = `
      {
        const mm = [];
        for (let r = 0; r < nT; r++){ const c = asg[r]; if (c >= 0 && c < nD && pinfo[r][c]) mm.push(activeNow[r]); }
        for (let p = 0; p < mm.length; p++) for (let q = p + 1; q < mm.length; q++){
          if (mm[p].id < 0 || mm[q].id < 0) continue;
          const lo = Math.min(mm[p].id, mm[q].id), hi = Math.max(mm[p].id, mm[q].id);
          const rec = PAIR[lo + '_' + hi] || (PAIR[lo + '_' + hi] = {close: [], co: -1e9});
          rec.co = i;
        }
      }`;

const DUP = `
    if (CFG.dup){
      const live = active.filter(tr => tr.last === i && tr.id > 0);
      if (live.length && active.length > live.length){
        for (let k = active.length - 1; k >= 0; k--){
          const a = active[k];
          if (a.last === i || a.id < 0) continue;
          let killer = null;
          for (const b of live){
            if (b.id === a.id) continue;
            const d = Math.hypot(a.z[0] - b.z[0], a.z[1] - b.z[1]);
            if (d > CFG.dupDist) continue;
            const hr = (a.h + 1) / (b.h + 1);
            if (hr < 0.6 || hr > 1.6) continue;
            const lo = Math.min(a.id, b.id), hi = Math.max(a.id, b.id);
            const rec = PAIR[lo + '_' + hi] || (PAIR[lo + '_' + hi] = {close: [], co: -1e9});
            if (rec.close[rec.close.length - 1] !== i) rec.close.push(i);
            while (rec.close.length && rec.close[0] < i - 20) rec.close.shift();
            const recentCo = i - rec.co <= 15;
            const cover = rec.close.filter(f => f > i - 15).length;
            if (!recentCo && cover >= CFG.dupCover){ killer = b; break; }
          }
          if (killer){
            retired.add(a.id);
            globalThis.DUPKILL.push({f: i, id: a.id, by: killer.id});
            active.splice(k, 1);
          }
        }
      }
    }`;

function build(cfg){
  let s = src0;
  const A1 = 'const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));';
  const A2 = 'const asg = hungarian(C);';
  const A3 = 'for (let j = 0; j < infos.length; j++){';
  const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
  const A5 = 'cur.push([tr.id, it.ix, it.iy, false, it.p]);';
  const A6 = 'if (step > MAX_STEP * gl + 0.05 || !sizeOk){';
  const A7 = 'tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;';
  const A8 = 'link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;';
  for (const a of [A1, A2, A3, A4, A5, A6, A7, A8]) if (!s.includes(a)) throw new Error('anchor missing: ' + a);

  s = s.replace(A1, 'const PAIR = (globalThis.PAIR = globalThis.PAIR || {});\n    ' + A1);
  s = s.replace(A2, A2 + COMARK);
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

  if (cfg.dup) s = s.replace(A3, DUP + '\n    ' + A3);

  const p = './_t_track_exp.js';
  fs.writeFileSync(p, s);
  delete require.cache[require.resolve(p)];
  return require(p);
}

/* ---------------- 数据 ---------------- */
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const names = GT.names;
const F = 30;
const VAR = 'ylp640_256';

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
  globalThis.PAIR = {}; globalThis.DUPKILL = [];
  globalThis.CFG = Object.assign({dup: false, dupDist: 0.25, dupCover: 10,
                                  birthMin: 0, confirmK: 1, gateK: 1, gateAdd: 0.05}, cfg);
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
    const f = Math.round(t * F);
    const m = {};
    for (const e of cur) if (e[4] && objIndex.has(e[4])) m[objIndex.get(e[4])] = e[0];
    frameIds[f] = m;
  }
  return {r, frameIds, rowsRaw, dupKill: globalThis.DUPKILL.length};
}

function evaluate(cfg){
  const {r, frameIds, rowsRaw, dupKill} = run(cfg);
  const perId = new Map();
  const perWho = new Map();
  const cov = new Map();
  for (let f = 0; f < rowsRaw.length; f++){
    const ids = frameIds[f] || {};
    for (let k = 0; k < rowsRaw[f][1].length; k++){
      const w = gtMap[f].get(key(rowsRaw[f][1][k].bbox));
      if (w == null) continue;
      const id = ids[k];
      if (w >= 0){
        if (!cov.has(w)) cov.set(w, [0, 0]);
        cov.get(w)[1]++;
        if (id != null) cov.get(w)[0]++;
      }
      if (id == null) continue;
      if (w >= 0){
        if (!perWho.has(w)) perWho.set(w, []);
        perWho.get(w).push({f, id});
      }
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0, f0: f, f1: f});
      const rec = perId.get(id);
      rec.n++; rec.f0 = Math.min(rec.f0, f); rec.f1 = Math.max(rec.f1, f);
      if (w >= 0) rec.who.set(w, (rec.who.get(w) || 0) + 1);
    }
  }
  let nImpure = 0, nBadFrames = 0;
  const impureList = [];
  for (const [id, rec] of perId){
    const ws = [...rec.who.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){
      nImpure++;
      const bad = ws.slice(1).reduce((s, [, n]) => s + n, 0);
      nBadFrames += bad;
      impureList.push([id, rec.n, names[ws[0][0]], ws[0][1], ws.slice(1).map(([w, n]) => names[w] + n).join('、')]);
    }
  }
  let nSeg = 0, b8 = 0, b30 = 0, bfar = 0, nBreak = 0;
  const perPerson = [];
  for (const [w, seq] of perWho){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let prev = null, brk = 0, x8 = 0, x30 = 0, xf = 0;
    for (const s of seq){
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
    nSeg += ids.size; nBreak += brk; b8 += x8; b30 += x30; bfar += xf;
    const c = cov.get(w) || [0, 1];
    perPerson.push([names[w], ids.size, brk, x8, x30, xf, (c[0] / Math.max(1, c[1]) * 100)]);
  }
  perPerson.sort((a, b) => b[2] - a[2]);
  const nShort = [...perId.values()].filter(rec => rec.n <= 5).length;
  let c0 = 0, c1 = 0;
  for (const v of cov.values()){ c0 += v[0]; c1 += v[1]; }
  return {r, nIds: perId.size, nImpure, nBadFrames, impureList, nSeg, nBreak, b8, b30, bfar,
          perPerson, nShort, dupKill, nRelink: r.nRelink, nRetired: r.nRetired,
          coverage: c0 / Math.max(1, c1) * 100};
}

const VARIANTS = [
  ['基线', {}],
  ['出生≥0.20', {birthMin: 0.20}],
  ['出生≥0.25', {birthMin: 0.25}],
  ['出生≥0.30', {birthMin: 0.30}],
  ['出生≥0.35', {birthMin: 0.35}],
  ['两帧确认', {confirmK: 2}],
  ['出生≥0.30+两帧确认', {birthMin: 0.30, confirmK: 2}],
  ['门限放宽1.35倍', {gateK: 1.35}],
  ['出生≥0.30+门限1.35', {birthMin: 0.30, gateK: 1.35}],
];

const out = [];
for (const [nm, cfg] of VARIANTS){
  const s = evaluate(cfg);
  out.push([nm, s]);
  console.log('跑完', nm, '→ 号', s.nIds, '串扰号', s.nImpure, '断点', s.nBreak, '覆盖', s.coverage.toFixed(1) + '%');
}

const pad = (v, n) => String(v).padStart(n);
console.log('\n变体                    号数 串扰号 串扰帧 ≤5帧 段数 断点 ≤8帧 9~30 >30  覆盖');
for (const [nm, s] of out){
  console.log(nm.padEnd(22) + pad(s.nIds, 5) + pad(s.nImpure, 6) + pad(s.nBadFrames, 6) +
    pad(s.nShort, 5) + pad(s.nSeg, 5) + pad(s.nBreak, 5) + pad(s.b8, 5) +
    pad(s.b30, 5) + pad(s.bfar, 5) + pad((s.coverage.toFixed(1) + '%'), 7));
}
console.log('\n串扰明细：');
for (const [nm, s] of out){
  console.log(' ' + nm.padEnd(20) + (s.impureList.length
    ? s.impureList.map(x => `#${x[0]}[${x[1]}帧 ${x[2]}${x[3]}+${x[4]}]`).join(' ')
    : '无'));
}
console.log('\n逐人（号数/断点/≤8/9~30/>30/覆盖）：');
for (const [nm, s] of out){
  console.log(' ' + nm.padEnd(20) + s.perPerson.map(p =>
    `${p[0]} ${p[1]}/${p[2]}/${p[3]}/${p[4]}/${p[5]}/${p[6].toFixed(0)}%`).join('  '));
}
