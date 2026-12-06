"""墓碑里该留什么：冻结位置 / 常加速度自由外推 / 带阻尼的外推，谁在断轨 N 帧后还能用？

用户的三个关键判断：
1. 删掉之后不再外推 → 墓碑冻结在第 8 帧的位置 → 人回来时位置早变了，基本用不上。
2. 所以墓碑必须继续外推。
3. 但自由外推会漂（本例空推 20 帧就漂了 1.08 m），所以还要阻尼/置信度衰减。

做法（只读 pose_exp_results.json，不改生产代码）：
- 复用 _t_gap_story.track_rows 精确复刻前端追踪，顺带记录每个 (t, id) 的卡尔曼状态与观测。
- 拿 170 s 里寿命 > 1000 帧的长轨迹当"真值"：在 t=i 时取状态，外推 N 帧，
  与 t=i+N 的真实观测比距离。要求 i..i+N 全程有该 ID 的观测（真连续，不是断轨后重连）。
- 三种墓碑：
    freeze   位置冻结（不预测，仅用于对比「删掉就不再外推」）
    ca       常加速度自由外推（就是现在 kf_predict 的行为）
    damp-λ   p += v; v *= λ（速度指数衰减，λ=0.90/0.95/0.98）
- 同时报"硬门放行率"：前端硬门 = 0.40×min(gap,8)+0.05 = 3.25 m（gap≥8 时封顶）。
  误差超过它的，就算墓碑活着也接不回来。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs      # noqa: E402
import _t_gap_story as S       # noqa: E402

FPS = 30.0
GAPS = [2, 4, 6, 8, 12, 16, 20, 30, 45, 60, 90]


def clone(kf):
    return {'p': list(kf['p']), 'v': list(kf['v']), 'a': list(kf['a']),
            'P': [[list(r) for r in kf['P'][0]], [list(r) for r in kf['P'][1]]]}


def run(kf, n, mode, lam=0.95):
    kf = clone(kf)
    for _ in range(n):
        if mode == 'freeze':
            return tuple(kf['p'])       # 冻结：立刻返回，位置永不更新
        if mode == 'damp':
            for ax in (0, 1):
                kf['p'][ax] += kf['v'][ax]
                kf['v'][ax] *= lam
                kf['a'][ax] *= lam
        else:
            S.kf_predict(kf)
    return tuple(kf['p'])


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']

    snap = {}
    S.MAX_GAP_OCC = 30
    tracks, _ = S.track_rows(rows, Hg, -1, -1, verbose=False, gap_plain=8, snap=snap)

    life, by_id = {}, {}
    for t, cur in tracks:
        for tid, _ in cur:
            life[tid] = life.get(tid, 0) + 1
            by_id.setdefault(tid, []).append(round(t, 3))
    long_ids = [i for i, v in life.items() if v > 1000]
    print('长轨迹（>1000 帧）%d 条：%s' % (len(long_ids), sorted(long_ids)))
    print('快照 %d 个 (t, id)' % len(snap))

    def at(t, tid):
        return snap.get((round(t, 3), tid))

    # 速度统计（解释漂移从哪来）
    vs = []
    for (t, tid), s in snap.items():
        vs.append(math.hypot(s['kf']['v'][0], s['kf']['v'][1]) * FPS)
    vs = np.array(vs)
    print('脚点速度：中位 %.2f m/s，p90 %.2f，p99 %.2f，max %.2f'
          % (np.median(vs), np.percentile(vs, 90), np.percentile(vs, 99), vs.max()))

    MODES = [('freeze', '冻结(不预测)', 0), ('ca', '常加速度自由外推', 0),
             ('damp', '阻尼 λ=0.98', 0.98), ('damp', '阻尼 λ=0.95', 0.95),
             ('damp', '阻尼 λ=0.90', 0.90)]
    res = {m[1]: {n: [] for n in GAPS} for m in MODES}

    for tid in long_ids:
        fs = by_id[tid]
        idx = {round(f, 3): k for k, f in enumerate(fs)}
        for a, ta in enumerate(fs):
            s = at(ta, tid)
            if not s:
                continue
            for n in GAPS:
                if a + n >= len(fs):
                    continue
                # 要求 i..i+n 连续（每帧都有观测），排除断轨后重连的假配对
                if round(fs[a + n] - ta, 3) != round(n / FPS, 3):
                    continue
                sb = at(fs[a + n], tid)
                if not sb:
                    continue
                for mode, label, lam in MODES:
                    q = run(s['kf'], n, mode, lam) if mode != 'freeze' else tuple(s['f'])
                    e = math.hypot(q[0] - sb['f'][0], q[1] - sb['f'][1])
                    res[label][n].append(e)

    print('\n%-18s %6s %7s %7s %7s %7s %7s' %
          ('墓碑里留什么', '样本', '中位', 'p25', 'p75', 'p90', '放行率'))
    print('  ── 误差单位米；放行率 = 误差 ≤ 3.25 m（前端硬门在断≥8帧时的上限）')
    for mode, label, lam in MODES:
        for n in (2, 4, 8, 12, 20, 30, 45, 60, 90):
            v = np.array(res[label][n]) if res[label][n] else np.array([np.nan])
            if len(v) < 5:
                continue
            print('断 %2d 帧(%.1fs) %-18s %6d %7.2f %7.2f %7.2f %7.2f %6.0f%%'
                  % (n, n / FPS, label, len(v), np.median(v),
                     np.percentile(v, 25), np.percentile(v, 75),
                     np.percentile(v, 90),
                     100.0 * np.mean(v <= 3.25)))
        print()

    # 重点：断 20 帧（本例那种）三种墓碑误差分布
    print('=== 断 20 帧（0.67 s）时，误差 <0.5 m / <1 m 的比例 ===')
    for mode, label, lam in MODES:
        v = np.array(res[label][20]) if res[label][20] else None
        if v is None or len(v) < 5:
            continue
        print('  %-18s 中位 %.2f m   <0.5 m %4.0f%%   <1 m %4.0f%%   最大 %.2f m'
              % (label, np.median(v), 100 * np.mean(v < 0.5),
                 100 * np.mean(v < 1.0), v.max()))

    # 落盘，供任务书引用
    out = {label: {str(n): (int(len(res[label][n])),
                            float(np.median(res[label][n])) if res[label][n] else None,
                            float(np.percentile(res[label][n], 90)) if res[label][n] else None)
                   for n in GAPS} for _, label, _ in MODES}
    with open(ROOT / '_t_tombstone.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('\n→ _t_tombstone.json')


if __name__ == '__main__':
    main()
