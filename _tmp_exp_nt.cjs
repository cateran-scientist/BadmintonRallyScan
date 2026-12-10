/* 只读实验：躯干缺失时改用「保守几何去重」，看能不能救回张华 57.6~57.93 那 11 帧。
   用法：node _tmp_exp_nt.cjs
*/
const fs = require('fs');
const V2 = require('./_tmp_track_v2_nt.js');
const OLD = require('./_t_track_extract_old.js');

const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const names = GT.names;
const F = 30, VAR = 'ylp640_256';
const rowsRaw = D.people[VAR];
for (let f = 0; f < rowsRaw.length; f++)
  rowsRaw[f][1].forEach((p, k) => { p.__raw = k; });

const key = b => b.map(x => x.toFixed(6)).join(',');
const gtMap = GT.frames.map(list => {
  const m = new Map();
  for (const d of list) m.set(key(d.bbox), d.who);
  return m;
});
const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
const toCourt = (ix, iy) => {
  const q0 = applyH(HI.Hg, ix * 640, iy * 360);
  if (!q0) return null;
  const q = [q0[0] * HI.SC[0], q0[1] * HI.SC[1]];
  if (!q.every(isFinite)) return null;
  if (q[0] < -12 || q[0] > 18 || q[1] < -12 || q[1] > 26) return null;
  return q;
};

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
      seen.add(w); total++;
      const id = ids[k] == null ? null : ids[k];
      if (id == null){ unt++; continue; }
      if (!perWho.has(w)) perWho.set(w, []);
      perWho.get(w).push({f, id});
      if (!perId.has(id)) perId.set(id, {who: new Map(), n: 0});
      const rec = perId.get(id);
      rec.n++; rec.who.set(w, (rec.who.get(w) || 0) + 1);
      const cur = rep.get(w), sc = ds[k].score || 0;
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

const measure = p => {
  const b = p && p.bbox;
  if (!b || b.length < 4) return null;
  const ft = OLD.footPtOf(p) || [(b[0] + b[2]) / 2, b[3]];
  const q = toCourt(ft[0], ft[1]);
  if (!q) return null;
  return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: ft[0], iy: ft[1], box: b.slice(0, 4)};
};
function runNew(cfg){
  const rows = rowsRaw.map(r => [r[0], r[1]]);
  const R = V2.trackRows2(rows, measure, Object.assign({reproj: (ix, iy) => toCourt(ix, iy)}, cfg));
  const frameIds = [];
  for (const [t, cur] of R.tracks){
    const f = Math.round(t * F), m = {};
    for (const e of cur) if (e[4]) m[e[4].__raw] = e[0];
    frameIds[f] = m;
  }
  return {frameIds, rowsRaw, R};
}

const RUNS = [];
const add = (nm, cfg) => RUNS.push([nm, runNew(cfg)]);
add('现行（躯干缺失直接丢）', {BIRTH: 0.35});
add('无躯干全保留', {BIRTH: 0.35, DROP_NT: 0});
add('保守 包含≥0.85', {BIRTH: 0.35, DROP_NT: 0, NT_CONT: 0.85});
add('保守 包含≥0.93', {BIRTH: 0.35, DROP_NT: 0, NT_CONT: 0.93});
add('保守 0.85 + 踝可信', {BIRTH: 0.35, DROP_NT: 0, NT_CONT: 0.85, NT_ANK: 1});
add('保守 0.85 + 踝可信 + 门0', {BIRTH: 0, DROP_NT: 0, NT_CONT: 0.85, NT_ANK: 1});
add('出生门 0', {BIRTH: 0});

const pad = (v, n) => String(v).padStart(n);
console.log('方案                        号数 去重 无躯干 | 串扰号 串扰帧 | 检测级断点 ≤8 段 | 人物级断点 ≤8 段 | 未给号');
for (const [nm, R] of RUNS){
  const s = poc(R, 0, 5100), r = R.R;
  console.log(nm.padEnd(26) + pad(s.nIds, 5) + pad(r.nDedup ?? '-', 5) + pad(r.nNoTorso ?? '-', 8) +
    ' |' + pad(s.nImpure, 7) + pad(s.nBad, 7) +
    ' |' + pad(s.brkD, 8) + pad(s.b8D, 4) + pad(s.nSegD, 4) +
    ' |' + pad(s.brkP, 8) + pad(s.b8P, 4) + pad(s.nSegP, 4) +
    ' |' + pad(s.pUnt, 5) + '/' + s.pTotal + pad(((1 - s.pUnt / Math.max(1, s.pTotal)) * 100).toFixed(1) + '%', 8));
}

/* 保守变体：被保留的无躯干框是谁、在哪些时刻 */
{
  const thr = {CONT: 0.85, TRANS: 0.06, SHAPE: 0.12, DROP_NT: 0, NT_CONT: 0.85, NT_ANK: 1};
  let kept = [], dup = 0, noank = 0;
  for (let f = 0; f < rowsRaw.length; f++){
    const r = V2.dedupFrame(rowsRaw[f][1], thr);
    const keptSet = new Set(r.keep);
    for (const p of rowsRaw[f][1]){
      if (V2.torsoOf(p) || !keptSet.has(p)) continue;
      const w = gtMap[f].get(key(p.bbox));
      kept.push({f, t: f / 30, who: w == null ? null : names[w] ?? w, score: p.score,
                 h: (p.bbox[3] - p.bbox[1]) * 360});
    }
    for (const k of r.killed){
      if (k.why === 'no_torso_dup') dup++;
      if (k.why === 'no_torso_noankle') noank++;
    }
  }
  console.log('\n保守 0.85+踝可信：保留无躯干框 %d 个，几何判重丢弃 %d 个，无踝丢弃 %d 个', kept.length, dup, noank);
  const byWho = {};
  for (const k of kept) byWho[k.who ?? '未标'] = (byWho[k.who ?? '未标'] || 0) + 1;
  console.log('  保留的按标注：', JSON.stringify(byWho));
  console.log('  保留的时刻：', kept.map(k => k.t.toFixed(2) + 's(' + (k.who ?? '未标') + ')').join(' '));
}

/* 保守变体：57.60~57.93 那 11 个框到底挂到哪个号；57.97 的张华框是不是接回同一个号 */
{
  const nm = '保守 0.85 + 踝可信';
  const R = RUNS.find(x => x[0] === nm)[1];
  console.log('\n=== ' + nm + '：57.60~58.00 的号 ===');
  for (let f = 1728; f <= 1740; f++){
    const ids = R.frameIds[f] || {};
    const parts = [];
    for (let k = 0; k < rowsRaw[f][1].length; k++){
      const p = rowsRaw[f][1][k];
      const w = gtMap[f].get(key(p.bbox));
      const id = ids[k];
      if (id == null && (w == null || w < 0)) continue;
      parts.push('k' + k + '→' + (id == null ? '无号' : '#' + id) +
                 '(' + (w == null ? '未标' : (w < 0 ? '未归人' : names[w])) + ')');
    }
    console.log('  ' + (f / 30).toFixed(2) + 's  ' + parts.join('  '));
  }
}

/* 保守变体的人物级断点明细（只看张华前后） */
{
  const nm = '保守 0.85 + 踝可信';
  const R = RUNS.find(x => x[0] === nm)[1];
  const perWhoP = new Map();
  for (let f = 0; f < 5100; f++){
    const ids = R.frameIds[f] || {}, ds = rowsRaw[f][1], rep = new Map(), seen = new Set();
    for (let k = 0; k < ds.length; k++){
      const w = gtMap[f].get(key(ds[k].bbox));
      if (w == null || w < 0) continue;
      seen.add(w);
      if (ids[k] == null) continue;
      const cur = rep.get(w), sc = ds[k].score || 0;
      if (!cur || sc > cur.sc) rep.set(w, {id: ids[k], sc});
    }
    for (const w of seen) if (rep.has(w)){
      if (!perWhoP.has(w)) perWhoP.set(w, []);
      perWhoP.get(w).push({f, id: rep.get(w).id});
    }
  }
  console.log('\n=== ' + nm + ' 张华的编号段 ===');
  const seq = (perWhoP.get(names.indexOf('张华')) || []).sort((a, b) => a.f - b.f);
  let cur = null, start = null, prev = null;
  for (const s of seq){
    if (s.id !== cur){
      if (cur != null) console.log('  #%d  %s ~ %s  (%d 帧)', cur, (start / 30).toFixed(2) + 's', (prev / 30).toFixed(2) + 's', prev - start + 1);
      cur = s.id; start = s.f;
    }
    prev = s.f;
  }
  if (cur != null) console.log('  #%d  %s ~ %s  (%d 帧)', cur, (start / 30).toFixed(2) + 's', (prev / 30).toFixed(2) + 's', prev - start + 1);
}
