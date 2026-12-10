/* 「同头双框」去重实验。
   现象（§18.6 的同源问题）：同一个人在**同一帧**被检出两个框 —— 全身框（高分）+
   只有上半身的截断框（低分），两个框的**上边缘几乎重合**（差 0~2 px），
   截断框整个落在全身框里面，框底却停在腰上 ⇒ 脚点在地面上偏 2~4 米。
   追踪器把这两个框当成两个人 ⇒ 两个号在同一个人身上来回抢（号抖动）。

   去重规则（只在同一帧内）：A 落在 B 里面（包含度 ≥ CONT）且 |A顶 − B顶| ≤ TOP 像素
   且 A 的分数更低 ⇒ 丢掉 A。分数高的那个留下（通常是全身框）。

   指标两套并报：
     1) 检测级（沿用之前的定义，扣分口径，对去重不利）
     2) 人物级（每帧取该人分数最高那个检测的号当代表 ⇒ 盯「这个人的编号会不会变」）
   用法：node _t_exp11.cjs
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

/* ---------- 同帧去重 ----------
   几何条件：A 的面积有 ≥CONT 落在 B 内；|上边缘差| ≤ TOPS 像素；
   骨架条件：两个框的 17 个关键点里，两框都可信（≥0.4）的点 ≥4 个，
             其中 ≥SKEL 比例的点位置一致（差距 ≤ 框高的 5%）；
   分数条件：A 分数低于 B ⇒ 丢 A。 */
function skelAgree(a, b){
  const ka = a.kpts, kb = b.kpts;
  if (!ka || !kb || ka.length < 17 || kb.length < 17) return -1;
  const H = Math.max((a.bbox[3] - a.bbox[1]) * 360, (b.bbox[3] - b.bbox[1]) * 360);
  let shared = 0, agree = 0;
  for (let j = 0; j < 17; j++){
    if (!(ka[j][2] >= 0.4) || !(kb[j][2] >= 0.4)) continue;
    shared++;
    const d = Math.hypot((ka[j][0] - kb[j][0]) * 640, (ka[j][1] - kb[j][1]) * 360);
    if (d <= 0.05 * H) agree++;
  }
  if (shared < 4) return -1;
  return agree / shared;
}

/* 四条件判据用的骨架统计：共同关节数 + 平均位置差（÷框高） */
function skelStats(a, b){
  const ka = a.kpts, kb = b.kpts;
  if (!ka || !kb || ka.length < 17 || kb.length < 17) return {shared: 0, dev: 9};
  const H = Math.max((a.bbox[3] - a.bbox[1]) * 360, (b.bbox[3] - b.bbox[1]) * 360);
  let shared = 0, sum = 0;
  for (let j = 0; j < 17; j++){
    if (!(ka[j][2] >= 0.4) || !(kb[j][2] >= 0.4)) continue;
    shared++;
    sum += Math.hypot((ka[j][0] - kb[j][0]) * 640, (ka[j][1] - kb[j][1]) * 360) / H;
  }
  return {shared, dev: shared ? sum / shared : 9};
}

/* 四条件去重：包含度 ≥0.95、上边缘差 ≤2 px、共同关节 ≥6、平均位置差 ≤0.05×框高。
   只砍分数低的那个。 */
function dedupFrame4(ds){
  const order = ds.map((d, i) => i).sort((a, b) => (ds[b].score || 0) - (ds[a].score || 0));
  const keep = [];
  const killed = [];
  for (const i of order){
    const a = ds[i], ba = a.bbox;
    const aa = (ba[2] - ba[0]) * (ba[3] - ba[1]);
    if (aa <= 0) continue;
    let dead = false;
    for (const j of keep){
      const b = ds[j], bb = b.bbox;
      const ix = Math.max(0, Math.min(ba[2], bb[2]) - Math.max(ba[0], bb[0]));
      const iy = Math.max(0, Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]));
      if (ix <= 0 || iy <= 0) continue;
      if ((ix * iy) / aa < 0.95) continue;
      if (Math.abs(ba[1] - bb[1]) * 360 > 2.0) continue;
      const st = skelStats(a, b);
      if (st.shared < 6 || st.dev > 0.05) continue;
      dead = true; break;
    }
    if (dead) killed.push(i); else keep.push(i);
  }
  return {keep: keep.sort((a, b) => a - b), killed};
}

/* 骨架平均位置差去重：A 有 ≥CONT 落在 B 内 + 共同关节 ≥SHMIN + 平均位置差 ≤DEVMAX×框高。
   只砍分数低的那个。这是「用户提的骨架重合度」的干净版：不再数「几个点刚好过门」，
   直接看整体平均位置差（同人实测 0.008~0.056，异人最小 0.065）。 */
function dedupFrameDev(ds, CONT, SHMIN, DEVMAX){
  const order = ds.map((d, i) => i).sort((a, b) => (ds[b].score || 0) - (ds[a].score || 0));
  const keep = [];
  const killed = [];
  for (const i of order){
    const a = ds[i], ba = a.bbox;
    const aa = (ba[2] - ba[0]) * (ba[3] - ba[1]);
    if (aa <= 0) continue;
    let dead = false;
    for (const j of keep){
      const b = ds[j], bb = b.bbox;
      const ix = Math.max(0, Math.min(ba[2], bb[2]) - Math.max(ba[0], bb[0]));
      const iy = Math.max(0, Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]));
      if (ix <= 0 || iy <= 0) continue;
      if ((ix * iy) / aa < CONT) continue;
      const st = skelStats(a, b);
      if (st.shared < SHMIN || st.dev > DEVMAX) continue;
      dead = true; break;
    }
    if (dead) killed.push(i); else keep.push(i);
  }
  return {keep: keep.sort((a, b) => a - b), killed};
}

function dedupFrame(ds, CONT, TOPS, SKEL){
  const order = ds.map((d, i) => i).sort((a, b) => (ds[b].score || 0) - (ds[a].score || 0));
  const keep = [];
  const killed = [];
  for (const i of order){
    const a = ds[i], ba = a.bbox;
    const aa = (ba[2] - ba[0]) * (ba[3] - ba[1]);
    if (aa <= 0){ continue; }
    let dead = false;
    for (const j of keep){
      const b = ds[j], bb = b.bbox;
      let ok = true;
      if (CONT > 0){
        const ix = Math.max(0, Math.min(ba[2], bb[2]) - Math.max(ba[0], bb[0]));
        const iy = Math.max(0, Math.min(ba[3], bb[3]) - Math.max(ba[1], bb[1]));
        if (ix <= 0 || iy <= 0) ok = false;
        else if ((ix * iy) / aa < CONT) ok = false;
      }
      if (ok && TOPS > 0 && Math.abs(ba[1] - bb[1]) * 360 > TOPS) ok = false;
      if (ok && SKEL > 0){
        const ag = skelAgree(a, b);
        if (ag < 0 || ag < SKEL) ok = false;
      }
      if (ok){ dead = true; break; }
    }
    if (dead) killed.push(i); else keep.push(i);
  }
  return {keep: keep.sort((a, b) => a - b), killed};
}

function buildRows(CONT, TOPS, SKEL, DED4, DEVMIN){
  const rowsRaw = D.people[VAR];
  let nKill = 0;
  const rows = rowsRaw.map((r, f) => {
    let ds = r[1];
    if (DEVMIN > 0){
      const {keep, killed} = dedupFrameDev(ds, 0.85, 4, DEVMIN);
      nKill += killed.length;
      ds = keep.map(i => ds[i]);
    } else if (DED4){
      const {keep, killed} = dedupFrame4(ds);
      nKill += killed.length;
      ds = keep.map(i => ds[i]);
    } else if (CONT > 0 || TOPS > 0 || SKEL > 0){
      const {keep, killed} = dedupFrame(ds, CONT, TOPS, SKEL);
      nKill += killed.length;
      ds = keep.map(i => ds[i]);
    }
    return [r[0], ds.map(p => { p.__raw = rowsRaw[f][1].indexOf(p); return p; })];
  });
  return {rows, rowsRaw, nKill};
}

function buildTracker(birthMin, sticky, stickyIoU){
  let s = src0;
  const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
  if (!s.includes(A4)) throw new Error('anchor missing');
  if (sticky > 0){
    /* 单调粘性：这一帧之前「刚配上的」那条轨优先。上帧配上的罚 0，漏一帧罚 W，最多罚 3 帧的量。
       治「一个检测、两个号在抢、每帧换一个」的号抖动（IoU 粘性无效：两条轨的上一帧框几乎一样）。 */
    const A5 = 'const asg = hungarian(C);';
    if (!s.includes(A5)) throw new Error('anchor missing asg');
    s = s.replace(A5, `
      for (let r = 0; r < nT; r++) for (let c = 0; c < nD; c++){
        if (C[r][c] >= BIG) continue;
        C[r][c] += ${sticky} * Math.min(Math.max(i - activeNow[r].last - 1, 0), 3);
      }
      ` + A5);
  }
  if (birthMin > 0){
    s = s.replace(A4, `if (it.p.score == null || it.p.score < CFG.birthMin) continue;
      ${A4}`);
  }
  const p = './_t_track_exp11.js';
  fs.writeFileSync(p, s);
  delete require.cache[require.resolve(p)];
  return require(p);
}

const measureOf = M => p => {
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

function run(cfg){
  const {rows, rowsRaw, nKill} = buildRows(cfg.CONT || 0, cfg.TOPS || 0, cfg.SKEL || 0, cfg.DED4 || 0, cfg.DEV || 0);
  globalThis.CFG = {birthMin: cfg.birthMin || 0};
  const M = buildTracker(globalThis.CFG.birthMin, cfg.STICKW || 0);
  const measure = measureOf(M);
  const r = M.trackRows(rows, measure, true);
  const frameIds = [];
  for (const [t, cur] of r.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4]) m[e[4].__raw] = e[0];   /* 原始下标 → 号 */
    frameIds[f] = m;
  }
  return {r, frameIds, rowsRaw, nKill};
}

/* ---------- 指标 ---------- */
function cnt(seqs){
  let brk = 0, b8 = 0, b30 = 0, nSeg = 0;
  for (const [, seq] of seqs){
    seq.sort((a, b) => a.f - b.f);
    const ids = new Set();
    let cur = null, prevF = null;
    for (const s of seq){
      if (s.id !== cur){
        if (cur != null){
          brk++;
          const g = s.f - prevF;
          if (g <= 8) b8++; else if (g <= 30) b30++;
        }
        cur = s.id; ids.add(s.id);
      }
      prevF = s.f;
    }
    nSeg += ids.size;
  }
  return {brk, b8, b30, nSeg};
}

function poc(R, f0, f1){
  const {frameIds, rowsRaw} = R;
  const perId = new Map(), perWho = new Map(), perWhoP = new Map();
  let total = 0, unt = 0, pTotal = 0, pUnt = 0;
  for (let f = f0; f < f1; f++){
    const ids = frameIds[f] || {};
    const ds = rowsRaw[f][1];
    const seen = new Set(), rep = new Map();
    for (let k = 0; k < ds.length; k++){
      const w = gtMap[f].get(key(ds[k].bbox));
      if (w == null || w < 0) continue;
      seen.add(w);
      total++;
      const id = ids[k] == null ? null : ids[k];
      if (id == null){ unt++; continue; }
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0});
      const rec = perId.get(id);
      rec.n++; rec.who.set(w, (rec.who.get(w) || 0) + 1);
      const cur = rep.get(w);
      const sc = ds[k].score || 0;
      if (!cur || sc > cur.sc) rep.set(w, {id, sc});
    }
    for (const w of seen){
      pTotal++;
      if (!rep.has(w)){ pUnt++; continue; }
      if (!perWhoP.has(w)) perWhoP.set(w, []);
      perWhoP.get(w).push({f, id: rep.get(w).id});
    }
  }
  let nImpure = 0, nBad = 0;
  for (const [, rec] of perId){
    const ws = [...rec.who.entries()].filter(([, n]) => n >= 2).sort((a, b) => b[1] - a[1]);
    if (ws.length >= 2){ nImpure++; nBad += ws.slice(1).reduce((s, [, n]) => s + n, 0); }
  }
  const a = cnt(perWho), b = cnt(perWhoP);
  return {nIds: perId.size, nImpure, nBad,
          brkD: a.brk, b8D: a.b8, b30D: a.b30, nSegD: a.nSeg,
          brkP: b.brk, b8P: b.b8, b30P: b.b30, nSegP: b.nSeg,
          total, unt, pTotal, pUnt};
}

/* 组合方案的人物级断点明细 */
function detail(R, nm){
  const {frameIds, rowsRaw} = R;
  const perWhoP = new Map();
  for (let f = 0; f < 5100; f++){
    const ids = frameIds[f] || {}, ds = rowsRaw[f][1], rep = new Map(), seen = new Set();
    for (let k = 0; k < ds.length; k++){
      const w = gtMap[f].get(key(ds[k].bbox));
      if (w == null || w < 0) continue;
      seen.add(w);
      if (ids[k] == null) continue;
      const cur = rep.get(w), sc = ds[k].score || 0;
      if (!cur || sc > cur.sc) rep.set(w, {id: ids[k], sc, k});
    }
    for (const w of seen) if (rep.has(w)){
      if (!perWhoP.has(w)) perWhoP.set(w, []);
      const r = rep.get(w);
      perWhoP.get(w).push({f, id: r.id, sc: r.sc, k: r.k});
    }
  }
  const out = [];
  for (const [w, seq] of perWhoP){
    seq.sort((a, b) => a.f - b.f);
    for (let n = 1; n < seq.length; n++){
      if (seq[n].id === seq[n - 1].id) continue;
      /* 缺口里到底是「人没被检出」还是「检出了没给号」 */
      let nNoDet = 0, nNoId = 0;
      for (let f = seq[n - 1].f + 1; f < seq[n].f; f++){
        const ds = rowsRaw[f][1] || [];
        let has = false;
        for (const d of ds){
          const ww = gtMap[f].get(key(d.bbox));
          if (ww === w){ has = true; break; }
        }
        if (has) nNoId++; else nNoDet++;
      }
      out.push({who: w, f0: seq[n - 1].f, f1: seq[n].f, id0: seq[n - 1].id, id1: seq[n].id,
                s0: seq[n - 1].sc, s1: seq[n].sc, nNoDet, nNoId});
    }
  }
  out.sort((a, b) => a.f0 - b.f0);
  console.log('\n=== ' + nm + ' 人物级断点明细（' + out.length + ' 个）===');
  for (const d of out.slice(0, 60)){
    console.log('  ' + names[d.who].padEnd(4) + ' #' + d.id0 + '→#' + d.id1 + '  ' +
      (d.f0 / 30).toFixed(2) + 's  gap ' + String(d.f1 - d.f0).padStart(3) +
      '  分 ' + d.s0.toFixed(2) + '→' + d.s1.toFixed(2) +
      '  缺口里 无人检出 ' + d.nNoDet + ' / 有检出没号 ' + d.nNoId);
  }
}

const VARIANTS = [
  ['基线', {}],
  ['出生0.35', {birthMin: 0.35}],
  ['骨架差≤0.06', {DEV: 0.06}],
  ['骨架差≤0.05', {DEV: 0.05}],
  ['0.35+骨架差0.06', {birthMin: 0.35, DEV: 0.06}],
  ['0.35+骨架差0.06+粘0.35', {birthMin: 0.35, DEV: 0.06, STICKW: 0.35}],
  ['0.35+四条件+粘0.35', {birthMin: 0.35, DED4: 1, STICKW: 0.35}],
];
const all = [];
for (const [nm, cfg] of VARIANTS){
  const R = run(cfg);
  R.pId = new Map();
  all.push([nm, poc(R, 0, 5100), R.nKill, R.r.nIds, R]);
  console.log('跑完', nm, '杀框', R.nKill, '号', R.r.nIds);
}

const pad = (v, n) => String(v).padStart(n);
console.log('\n全片 2:50（0~5099 帧）');
console.log('方案              号数 杀框 串扰号 串扰帧 | 检测级 断点 ≤8 段 | 人物级 断点 ≤8 段 | 人-帧未给号');
for (const [nm, s, k, nIds] of all){
  console.log(nm.padEnd(18) + pad(nIds, 5) + pad(k, 5) + pad(s.nImpure, 6) + pad(s.nBad, 5) +
    '  |' + pad(s.brkD, 6) + pad(s.b8D, 4) + pad(s.nSegD, 4) +
    '  |' + pad(s.brkP, 6) + pad(s.b8P, 4) + pad(s.nSegP, 4) +
    '  |' + pad(s.pUnt, 5) + '/' + s.pTotal + pad(((1 - s.pUnt / Math.max(1, s.pTotal)) * 100).toFixed(1) + '%', 8));
}

/* 留出验证：前 2:00 调、后 0:50 只验（§30A.1） */
const WINS = [['前 2:00', 0, 3600], ['后 0:50', 3600, 5100]];
for (const [wn, a, b] of WINS){
  console.log('\n' + wn + '  方案              号数 串扰号 串扰帧  人断点 ≤8帧 段  覆盖');
  for (const [nm, , , , R] of all){
    const s2 = poc(R, a, b);
    console.log('       ' + nm.padEnd(18) + pad(s2.nIds, 5) + pad(s2.nImpure, 6) + pad(s2.nBad, 5) +
      pad(s2.brkP, 7) + pad(s2.b8P, 5) + pad(s2.nSegP, 4) + '  ' +
      ((1 - s2.pUnt / Math.max(1, s2.pTotal)) * 100).toFixed(1) + '%');
  }
}

/* 把「推荐方案下没拿到号的真人检测」落盘，供出图 */
{
  const row = all.find(a => a[0] === '0.35+四条件+粘0.35');
  if (row){
    const R = row[4];
    const out = [];
    for (let f = 0; f < 5100; f++){
      const ids = R.frameIds[f] || {};
      const ds = R.rowsRaw[f][1];
      for (let k = 0; k < ds.length; k++){
        if (ids[k] != null) continue;
        const w = gtMap[f].get(key(ds[k].bbox));
        if (w == null || w < 0) continue;
        out.push({f, who: w, bbox: ds[k].bbox, score: ds[k].score,
                  h: Math.round((ds[k].bbox[3] - ds[k].bbox[1]) * 1080)});
      }
    }
    fs.writeFileSync('_t_unassigned.json', JSON.stringify(out));
    console.log('\n未给号的真人检测', out.length, '条 → _t_unassigned.json');
    const byWho = {};
    for (const o of out) byWho[GT.names[o.who]] = (byWho[GT.names[o.who]] || 0) + 1;
    console.log('按人：', JSON.stringify(byWho));
  }
}
