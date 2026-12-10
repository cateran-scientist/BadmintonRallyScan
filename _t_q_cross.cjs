/* 只读诊断：0:26.87（帧 806）为什么把「吴」的框挂到了 cici 的 #10 上。
   不写任何文件，只在内存里跑生产追踪代码并打印那一帧的候选与代价。
   用法：node _t_q_cross.cjs [帧号]
*/
const fs = require('fs');
const HI = JSON.parse(fs.readFileSync('_t_hi.json', 'utf8'));
const D = JSON.parse(fs.readFileSync('pose_exp_results.json', 'utf8'));
const VAR = 'ylp640_256';
const rowsRaw = D.people[VAR];
const FOCUS = +(process.argv[2] || 806);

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

const SRC = fs.readFileSync('_t_track_extract.js', 'utf8');

function build({ maxGap, heightGate, loud }) {
  let s = SRC;
  if (maxGap != null) {
    const before = s;
    s = s.replace(/const MAX_STEP = 0\.40, MAX_GAP = 8, MAX_GAP_OCC = 30;/,
                  'const MAX_STEP = 0.40, MAX_GAP = ' + maxGap + ', MAX_GAP_OCC = ' + maxGap + ';');
    if (s === before) throw new Error('MAX_GAP 替换失败');
  }
  if (heightGate) {
    const before = s;
    s = s.replace(/const sizeOk = [\s\S]*?<= 2\.0;/,
      'const hr = (it.h + 1) / (tr.h + 1);\n' +
      '            const sizeOk = 0.5 <= (it.w + 1) / (tr.w + 1) <= 2.0 &&\n' +
      '                           (gap >= 3 ? (0.5 <= hr && hr <= 2.0) : (0.78 <= hr && hr <= 1.28));');
    if (s === before) throw new Error('sizeOk 替换失败');
  }
  if (loud) {
    s = s.replace(/const gate = MAX_STEP \* gl \+ 0\.05 \+ GATE_PX \* it\.mpp;/,
      'const gate = MAX_STEP * gl + 0.05 + GATE_PX * it.mpp;\n' +
      '            if (i === ' + FOCUS + ') console.log("    配对 #" + tr.id + " ↔ 检测 " + c +\n' +
      '              "  距离 " + step.toFixed(2) + "  门 " + gate.toFixed(2) +\n' +
      '              "  宽比 " + ((it.w + 1) / (tr.w + 1)).toFixed(2) +\n' +
      '              "  高比 " + ((it.h + 1) / (tr.h + 1)).toFixed(2) +\n' +
      '              "  " + (step > gate ? "超距离" : (!sizeOk ? "超尺寸" : "可行")));');
    s = s.replace(/      const asg = hungarian\(C\);/,
      '      if (i === ' + FOCUS + '){\n' +
      '        console.log("--- 帧 " + i + "  候选轨迹 " + nT + " 条，检测 " + nD + " 个");\n' +
      '        for (let r = 0; r < nT; r++){ const tr = activeNow[r];\n' +
      '          console.log("  轨迹 #" + tr.id + " 上次第 " + tr.last + " 帧（断 " + (i - tr.last) + "）" +\n' +
      '            " 框高 " + tr.h.toFixed(1) + " 实测位置 " + tr.z.map(v => v.toFixed(2)).join(",")); }\n' +
      '        for (let c = 0; c < nD; c++){ const it = infos[c];\n' +
      '          console.log("  检测 " + c + " 框高 " + it.h.toFixed(1) + " 分数 " + it.score.toFixed(2) +\n' +
      '            " 位置 " + it.f.map(v => v.toFixed(2)).join(",")); }\n' +
      '      }\n' +
      '      const asg = hungarian(C);');
  }
  const m = {exports: {}};
  new Function('module', 'exports', 'require', s)(m, m.exports, require);
  return m.exports;
}

function run(cfg, tag) {
  const X = build(cfg);
  const measure = p => {
    const b = p && p.bbox;
    if (!b) return null;
    const fp = X.poseFootOf(p, X.poseTorso(p));
    const q = toCourt(fp.ix, fp.iy);
    if (!q) return null;
    const qy = toCourt(fp.ix, Math.min(1, fp.iy + 1 / 360));
    return {f: q, w: (b[2] - b[0]) * 640, h: (b[3] - b[1]) * 360, ix: fp.ix, iy: fp.iy,
            mpp: qy ? Math.hypot(q[0] - qy[0], q[1] - qy[1]) : 0, box: b.slice(0, 4)};
  };
  const R = X.trackRows(rowsRaw.map(r => [r[0], r[1]]), measure, true);
  const at = f => {
    const row = R.tracks.find(([t]) => Math.round(t * 30) === f);
    return row ? row[1].map(e => '#' + e[0] + ' h' + Math.round((e[4].bbox[3] - e[4].bbox[1]) * 360)) : [];
  };
  console.log('\n【' + tag + '】 号数 ' + R.nIds);
  for (const f of [804, 806, 812, 822, 824, 826, 852, 854, 1000, 1300, 1730])
    console.log('   %s  %s', String(f).padStart(4), at(f).join('  '));
  return R;
}

run({ loud: true }, '现状：最多等 8 帧，框高只做 0.5~2.0 的门');
run({ maxGap: 30 }, '只把等待放到 30 帧');
run({ heightGate: true }, '只加框高一致性（断 1~2 帧要 0.78~1.28 倍）');
run({ maxGap: 30, heightGate: true }, '两个都加');
