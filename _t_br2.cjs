/* 断点归因 v2：可带参数跑（出生分数门 / 低分框收紧），看剩下的断点是什么。
   用法：node _t_br2.cjs [birthMin]
*/
const fs = require('fs');

const BIRTH = process.argv[2] ? parseFloat(process.argv[2]) : 0;

const src = fs.readFileSync('_t_track_extract.js', 'utf8');
const A1 = 'const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));';
const A2 = 'const asg = hungarian(C);';
const A3 = 'retired.add(active[k].id);';
const A4 = 'const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,';
for (const a of [A1, A2, A3, A4]) if (!src.includes(a)) throw new Error('anchor missing: ' + a);

let dbg = src
  .replace(A1, A1 + `
    globalThis.TR[i] = {i, nDet: infos.length,
      alive: active.map(t => ({id: t.id, last: t.last, gap: i - t.last, limit: gapLimitFor(t, infos), sc: t.sc})),
      matched: [], un: [], deleted: []};`)
  .replace(A2, A2 + `
    {
      const T_ = globalThis.TR[i];
      for (let r = 0; r < nT; r++){
        const c = asg[r];
        const pc = (c >= 0 && c < nD) ? pinfo[r][c] : null;
        if (pc){
          T_.matched.push({id: activeNow[r].id, det: c, step: pc.step, gap: pc.gap});
        } else {
          const tr = activeNow[r];
          const cand = [];
          for (let cc = 0; cc < nD; cc++){
            const it = infos[cc], gap = i - tr.last, gl = Math.min(gap, GAP_DIST_CAP);
            const step = Math.hypot(it.f[0] - tr.z[0], it.f[1] - tr.z[1]);
            const rw = (it.w + 1) / (tr.w + 1), rh = (it.h + 1) / (tr.h + 1);
            cand.push({det: cc, step, gate: MAX_STEP * gl + 0.05, sizeOk: 0.5 <= rw && rw <= 2.0 && 0.5 <= rh && rh <= 2.0, sc: it.p.score});
          }
          cand.sort((a, b) => a.step - b.step);
          T_.un.push({id: tr.id, gap: i - tr.last, limit: gapLimitFor(tr, infos), lastSc: tr.sc, cand});
        }
      }
    }`)
  .replace(A3, A3 + `
    globalThis.TR[i].deleted.push({id: active[k].id, gap: i - active[k].last});`)
  .replace('tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box;',
    'tr.z = it.f; tr.w = it.w; tr.h = it.h; tr.last = i; tr.box = it.box; tr.sc = it.p.score;')
  .replace('link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box;',
    'link.z = it.f; link.w = it.w; link.h = it.h; link.last = i; link.box = it.box; link.sc = it.p.score;')
  .replace(A4, `if (CFG.birthMin > 0 && (it.p.score == null || it.p.score < CFG.birthMin)) continue;
      const tr = {id: nextId++, kf: kfNew(it.f[0], it.f[1]), z: it.f,`)
  .replace('cur.push([tr.id, it.ix, it.iy, false, it.p]);', 'tr.sc = it.p.score; cur.push([tr.id, it.ix, it.iy, false, it.p]);')
  .replace('out.push([t, cur]); foot.push([t, maxStep, nViol]);', `
    {
      const T_ = globalThis.TR[i];
      T_.idsByRaw = {};
      for (const row of cur) if (row[4] && row[4].__raw != null) T_.idsByRaw[row[4].__raw] = row[0];
    }
    out.push([t, cur]); foot.push([t, maxStep, nViol]);`);

fs.writeFileSync('_t_track_br2.js', dbg);
globalThis.TR = [];
globalThis.CFG = {birthMin: BIRTH};
delete require.cache[require.resolve('./_t_track_br2.js')];
const M = require('./_t_track_br2.js');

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
const rowsRaw = D.people[VAR];
const rows = rowsRaw.map(r => [r[0], r[1]]);
rows.forEach((row, f) => row[1].forEach((p, k) => { p.__raw = k; }));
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

const perWho = new Map();
for (let f = 0; f < rowsRaw.length; f++){
  const ids = (globalThis.TR[f] || {}).idsByRaw || {};
  for (let k = 0; k < rowsRaw[f][1].length; k++){
    const w = gtMap[f].get(key(rowsRaw[f][1][k].bbox));
    if (w == null || w < 0) continue;
    if (ids[k] == null) continue;
    if (!perWho.has(w)) perWho.set(w, []);
    perWho.get(w).push({f, id: ids[k], raw: k});
  }
}
const breaks = [];
for (const [w, seq] of perWho){
  seq.sort((a, b) => a.f - b.f);
  for (let n = 1; n < seq.length; n++){
    if (seq[n].id === seq[n - 1].id) continue;
    breaks.push({who: w, f0: seq[n - 1].f, f1: seq[n].f, id0: seq[n - 1].id, id1: seq[n].id,
                 raw: seq[n].raw, sc1: rowsRaw[seq[n].f][1][seq[n].raw].score,
                 sc0: rowsRaw[seq[n - 1].f][1][seq[n - 1].raw].score});
  }
}

const KIND = {
  oldHadOther: '旧轨接了别人',
  aliveUnmatched: '旧轨活着但没配上',
  deleted: '旧轨已按上限删除',
  goneEarly: '旧轨更早没了',
  newNoId: '新检测没给号（出生门）',
};

function classify(b){
  const T = globalThis.TR[b.f1];
  const gap = b.f1 - b.f0;
  if (!T) return {kind: 'noTrace', gap};
  const ids = T.idsByRaw || {};
  const seen = Object.keys(ids).map(Number).sort((a, c) => a - c);
  const ri = seen.indexOf(b.raw);
  if (ids[b.raw] == null) return {kind: 'newNoId', gap};
  const alive = T.alive.find(a => a.id === b.id0);
  if (alive){
    const m = T.matched.find(x => x.id === b.id0);
    if (m) return {kind: 'oldHadOther', gap, det: m.det, step: m.step, gapM: m.gap};
    const un = T.un.find(x => x.id === b.id0);
    const cand = un && ri >= 0 ? un.cand.find(c => c.det === ri) : null;
    const best = un ? un.cand[0] : null;
    return {kind: 'aliveUnmatched', gap, alive, cand, best};
  }
  for (let f = b.f1; f >= Math.max(0, b.f0 - 40); f--){
    const d = ((globalThis.TR[f] || {}).deleted || []).find(x => x.id === b.id0);
    if (d) return {kind: 'deleted', gap, delFrame: f, delGap: d.gap};
  }
  return {kind: 'goneEarly', gap};
}

const cnt = {}; const detail = [];
for (const b of breaks){ const c = classify(b); cnt[c.kind] = (cnt[c.kind] || 0) + 1; detail.push({...b, ...c}); }

console.log(`出生门 ${BIRTH} | 号 ${r.nIds} | 断点 ${breaks.length}`);
for (const [k, v] of Object.entries(cnt).sort((a, b) => b[1] - a[1])) console.log('  ' + (KIND[k] || k) + ': ' + v);

const byGap = [['≤8 帧', x => x.gap <= 8], ['9~30 帧', x => x.gap > 8 && x.gap <= 30], ['>30 帧', x => x.gap > 30]];
for (const [nm, fn] of byGap){
  const sub = detail.filter(fn);
  const c = {};
  for (const d of sub) c[d.kind] = (c[d.kind] || 0) + 1;
  console.log(`  ${nm}: ${sub.length}  ` + Object.entries(c).map(([k, v]) => `${KIND[k] || k} ${v}`).join(' / '));
}

console.log('\n≤8 帧断点的细节（前 45 条）：');
console.log('  人     旧→新    时刻       gap  类别              新框分 旧框分 判据');
for (const d of detail.filter(x => x.gap <= 8).sort((a, b) => a.f0 - b.f0).slice(0, 45)){
  let ex = '';
  if (d.kind === 'aliveUnmatched'){
    const c = d.cand;
    if (c) ex = `step ${c.step.toFixed(2)} / 门 ${c.gate.toFixed(2)} / 尺寸${c.sizeOk ? 'OK' : '卡'} / 最近候选 step ${d.best ? d.best.step.toFixed(2) : '?'}`;
    else ex = '（该检测追踪器没看到：脚点出界）';
  } else if (d.kind === 'oldHadOther') ex = `旧轨配到第 ${d.det} 个检测（step ${d.step.toFixed(2)}）`;
  else if (d.kind === 'deleted') ex = `删于第 ${d.delFrame} 帧（gap ${d.delGap}）`;
  else if (d.kind === 'newNoId') ex = '这一帧的新检测低于出生门 → 没给号';
  console.log(`  ${names[d.who].padEnd(4)} #${d.id0}→#${d.id1}  ${(d.f0 / F).toFixed(2)}s  ${String(d.gap).padStart(3)}  ` +
    `${(KIND[d.kind] || d.kind).padEnd(18)} ${d.sc1 != null ? d.sc1.toFixed(2) : '—'}  ${d.sc0 != null ? d.sc0.toFixed(2) : '—'}  ${ex}`);
}
