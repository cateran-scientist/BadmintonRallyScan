/* 断点归因：把「同一个人换号」的每一个断点，还原成当时的追踪器内部状态。
   只读：复制抽取出来的 trackRows 再插日志，不动 index.html。
   用法：node _t_breaks.cjs [变体] [--dump]
*/
const fs = require('fs');

const VAR = (process.argv[2] && !process.argv[2].startsWith('--')) ? process.argv[2] : 'ylp640_256';
const DUMP = process.argv.includes('--dump');

/* ---------- 1. 插桩 ---------- */
const src = fs.readFileSync('_t_track_extract.js', 'utf8');
const A1 = 'const activeNow = active.filter(tr => i - tr.last <= gapLimitFor(tr, infos));';
const A2 = 'const asg = hungarian(C);';
const A3 = 'retired.add(active[k].id);';
for (const a of [A1, A2, A3]) if (!src.includes(a)) throw new Error('anchor missing: ' + a);

let dbg = src
  .replace(A1, A1 + `
    globalThis.TR[i] = {i, nDet: infos.length,
      alive: active.map(t => ({id: t.id, last: t.last, gap: i - t.last, limit: gapLimitFor(t, infos)})),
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
            cand.push({det: cc, step, gate: MAX_STEP * gl + 0.05, sizeOk: 0.5 <= rw && rw <= 2.0 && 0.5 <= rh && rh <= 2.0});
          }
          cand.sort((a, b) => a.step - b.step);
          T_.un.push({id: tr.id, gap: i - tr.last, limit: gapLimitFor(tr, infos), blockedDet: (c >= 0 && c < nD) ? c : -1, cand});
        }
      }
    }`)
  .replace(A3, A3 + `
    globalThis.TR[i].deleted.push({id: active[k].id, gap: i - active[k].last});`)
  .replace('out.push([t, cur]); foot.push([t, maxStep, nViol]);', `
    {
      const T_ = globalThis.TR[i];
      T_.idsByRaw = {};
      for (const row of cur) if (row[4] && row[4].__raw != null) T_.idsByRaw[row[4].__raw] = row[0];
    }
    out.push([t, cur]); foot.push([t, maxStep, nViol]);`);

fs.writeFileSync('_t_track_dbg2.js', dbg);
globalThis.TR = [];
const M = require('./_t_track_dbg2.js');

/* ---------- 2. 数据与脚点 ---------- */
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const GT = JSON.parse(fs.readFileSync('_t_gt.json', 'utf8'));
const rowsRaw = D.people[VAR];

const applyH = (H, x, y) => {
  const d = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!d) return null;
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d, (H[1][0] * x + H[1][1] * y + H[1][2]) / d];
};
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

const rows = [];
for (let f = 0; f < rowsRaw.length; f++){
  const boxes = rowsRaw[f][1].map((p, k) => { p.__raw = k; return p; });
  rows.push([rowsRaw[f][0], boxes]);
}

/* 真值：按框位置建索引（两套数据顺序不同） */
const key = b => b.map(x => x.toFixed(6)).join(',');
const gtFrames = GT.frames.map(list => {
  const m = new Map();
  for (const d of list) m.set(key(d.bbox), d.who);
  return m;
});

const r = M.trackRows(rows, measure, true);
const names = GT.names;

/* 每帧：raw 检测下标 → 号 */
const idAt = f => (globalThis.TR[f] || {}).idsByRaw || {};

/* ---------- 3. 断点 ---------- */
const perWho = new Map();       // who -> [{f, id, raw}]
for (let f = 0; f < rowsRaw.length; f++){
  const ids = idAt(f);
  for (let k = 0; k < rowsRaw[f][1].length; k++){
    const w = gtFrames[f].get(key(rowsRaw[f][1][k].bbox));
    if (w == null || w < 0) continue;
    if (ids[k] == null) continue;      // 脚点出界、追踪器没看到这个检测
    if (!perWho.has(w)) perWho.set(w, []);
    perWho.get(w).push({f, id: ids[k], raw: k});
  }
}

const breaks = [];
for (const [w, seq] of perWho){
  seq.sort((a, b) => a.f - b.f);
  for (let n = 1; n < seq.length; n++){
    if (seq[n].id === seq[n - 1].id) continue;
    breaks.push({who: w, f0: seq[n - 1].f, f1: seq[n].f, id0: seq[n - 1].id, id1: seq[n].id, raw: seq[n].raw});
  }
}

/* ---------- 4. 分类 ---------- */
function classify(b){
  const gap = b.f1 - b.f0;
  const T = globalThis.TR[b.f1];
  if (!T) return {kind: 'noTrace', gap};
  const alive = T.alive.find(a => a.id === b.id0);
  if (alive){
    const m = T.matched.find(x => x.id === b.id0);
    const un = T.un.find(x => x.id === b.id0);
    const matchedDet = m ? m.det : -1;
    /* b.raw 是 raw 下标，要换成 infos 下标：用对象身份找 */
    const infosIdx = -1; // 由下面 cand 的 det 反查不到 raw，改走 rawIds
    if (m) return {kind: 'oldHadOther', gap, matchedDet, alive};
    const cand = (un.cand || []).find(c => c.det === b.rawInfo);
    return {kind: 'aliveUnmatched', gap, alive, un, cand};
  }
  /* 已不在 active：查它在哪一帧被删 */
  for (let f = b.f1; f >= Math.max(0, b.f0 - 35); f--){
    const d = (globalThis.TR[f] && globalThis.TR[f].deleted || []).find(x => x.id === b.id0);
    if (d) return {kind: 'deleted', gap, delFrame: f, delGap: d.gap,
                   occ: (globalThis.TR[f].alive.find(a => a.id === b.id0) || {}).limit};
  }
  return {kind: 'goneEarly', gap};
}

/* raw → infos 下标：插桩里没记，改为直接用「同一帧里 raw 顺序与 infos 顺序一致吗」核对 */
for (const b of breaks){
  const T = globalThis.TR[b.f1];
  if (T && T.nDet === undefined) continue;
  /* infos 顺序与 raw 顺序一致（都是按检测顺序 push，只是跳过了 measure 为空的），
     所以需要 raw→info 的映射；用被追踪器看到的最大 raw 反推不可靠，改为按顺序对齐 */
  b.rawInfo = -1;
  const ids = (T || {}).idsByRaw || {};
  const seen = Object.keys(ids).map(Number).sort((a, b2) => a - b2);
  const pos = seen.indexOf(b.raw);
  b.rawInfo = pos;
}

const cnt = {};
const detail = [];
for (const b of breaks){
  const c = classify(b);
  cnt[c.kind] = (cnt[c.kind] || 0) + 1;
  detail.push({...b, ...c, gap: b.f1 - b.f0});
}

/* ---------- 5. 报告 ---------- */
const F = 30;
console.log('变体', VAR, '| 追踪号', r.nIds, '| 退役', r.nRetired, '| 重连', r.nRelink);
console.log('断点总数', breaks.length);
const byGap = [['≤8 帧', x => x.gap <= 8], ['9~30 帧', x => x.gap > 8 && x.gap <= 30], ['>30 帧', x => x.gap > 30]];
for (const [nm, fn] of byGap){
  const sub = detail.filter(fn);
  const c = {};
  for (const d of sub) c[d.kind] = (c[d.kind] || 0) + 1;
  console.log(`  ${nm}: ${sub.length} 个  ` + Object.entries(c).map(([k, v]) => `${k} ${v}`).join(' / '));
}

const KINDNAME = {
  oldHadOther: '旧轨接了别人（串扰）',
  aliveUnmatched: '旧轨还活着但没配上',
  deleted: '旧轨已被上限删除',
  goneEarly: '旧轨更早就没了',
  noTrace: '无记录',
};
console.log('\n按类别：');
for (const [k, v] of Object.entries(cnt).sort((a, b) => b[1] - a[1])) console.log(`  ${KINDNAME[k] || k}: ${v}`);

console.log('\n逐个人：');
for (const [w, seq] of perWho){
  const ids = new Set(seq.map(s => s.id));
  const bs = detail.filter(d => d.who === w);
  const c = {};
  for (const d of bs) c[d.kind] = (c[d.kind] || 0) + 1;
  console.log(`  ${names[w]}: 号 ${ids.size} 个, 断点 ${bs.length}  ` + Object.entries(c).map(([k, v]) => `${KINDNAME[k] || k} ${v}`).join(' / '));
}

if (DUMP){
  console.log('\n明细（间隔 ≤30 帧的）：');
  console.log('  人     旧→新    时刻(前/后)   gap  类别            细节');
  for (const d of detail.filter(x => x.gap <= 30).sort((a, b) => a.f0 - b.f0)){
    let extra = '';
    if (d.kind === 'aliveUnmatched'){
      const cand = d.cand || (d.un.cand || []).find(c => c.det === d.rawInfo);
      extra = cand ? `step ${cand.step.toFixed(2)} / 门 ${cand.gate.toFixed(2)} / 尺寸${cand.sizeOk ? 'OK' : '卡'}` : '（找不到候选）';
      extra += ` | 旧轨当时 gap ${d.alive.gap} 上限 ${d.alive.limit} | 同帧可用检测 ${globalThis.TR[d.f1].nDet}`;
    } else if (d.kind === 'deleted'){
      extra = `删于第 ${d.delFrame} 帧（gap ${d.delGap}，当时上限 ${d.occ || '?'}）`;
    } else if (d.kind === 'oldHadOther'){
      extra = `旧轨这一帧配到了第 ${d.matchedDet} 个检测`;
    }
    console.log(`  ${names[d.who].padEnd(4)} #${d.id0}→#${d.id1}  ${(d.f0 / F).toFixed(2)}/${(d.f1 / F).toFixed(2)}s  ${String(d.gap).padStart(3)}  ${(KINDNAME[d.kind] || d.kind).padEnd(16)} ${extra}`);
  }
}
