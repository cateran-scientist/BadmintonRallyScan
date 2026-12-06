"""「断后未重连」那 19 例，逐例算新旧脚点的帧间位移。

目的：验证用户说的「几乎所有未重连都是 bug」，以及这些 bug 是不是同一个根因
——检测框底抖动被旧脚点（y 直接取框底）放大成 0.5~1 m 的假位移，撞上 0.45 m 硬门。
新脚点（§17.7：踝沿小腿外推 k=0.46 → 两脚底中点作水平线 → 与躯干竖线求交）不吃框底，
如果它把这些位移压回 0.45 m 以内，那这批换号就是新脚点能直接消掉的。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs   # noqa: E402
import _t_gap_story as S    # noqa: E402
import _t_fix_occ as F      # noqa: E402

K = 0.46


def foot_new(p):
    """§17.7.1 三步：返回 (x, y) 归一化坐标，以及用了几只脚底。"""
    b, kp = p['bbox'], p['kpts']
    conf = lambda i: kp[i][2] if i < len(kp) else -1
    torso = [kp[i] for i in (5, 6, 11, 12) if conf(i) > 0.2]
    tx = (sum(q[0] for q in torso) / len(torso)) if len(torso) >= 2 else (b[0] + b[2]) / 2
    soles = []
    for an, kn in ((15, 14), (16, 13)):
        if conf(an) < 0.2 or conf(kn) < 0.2:
            continue
        a, k = kp[an], kp[kn]
        if a[1] <= k[1]:                       # 踝必须在膝下方
            continue
        soles.append((a[0] + K * (a[0] - k[0]), a[1] + K * (a[1] - k[1])))
    if len(soles) == 2:
        sy = (soles[0][1] + soles[1][1]) / 2.0
    elif len(soles) == 1:
        sy = soles[0][1]
    else:
        sy = b[3]
    return tx, sy, len(soles)


def ground(Hg, x, y):
    v = Hg @ np.array([x * S.W, y * S.H, 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return (v[0] / v[2] * S.SC[0], v[1] / v[2] * S.SC[1])


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    out, nid = F.track(rows, Hg, 0.20, {})
    seq = {}
    for t, cur in out:
        for tid, it in cur:
            seq.setdefault(tid, []).append((t, it['f'], it['box'], it['h'], it['p']))

    # 未重连清单（与 _t_gap_unreconn.py 同判据）
    starts = {tid: s[0] for tid, s in seq.items()}
    ends = {tid: s[-1] for tid, s in seq.items()}
    hits = []
    for tid, (te, fe, be, he, pe) in ends.items():
        best = None
        for oid, (ts, fs, bs, hs, ps) in starts.items():
            if oid == tid or ts <= te or (ts - te) * 30.0 > 30:
                continue
            dd = math.hypot(fs[0] - fe[0], fs[1] - fe[1])
            if dd <= 1.0 and 0.5 <= (hs + 1) / (he + 1) <= 2.0:
                if best is None or ts < best[0]:
                    best = (ts, oid, dd)
        if best:
            hits.append((tid, te, best[1], best[0], best[2], round((best[0] - te) * 30)))

    print('未重连 %d 例，逐例对比新旧脚点位移（归一化坐标 → 米制）\n' % len(hits))
    print('%-4s %-4s %4s %9s %9s %9s  %s'
          % ('A', 'B', '断帧', '旧位移', '新位移', '旧框底Δpx', '新脚点用的脚底'))
    n_old_bad = n_new_ok = 0
    for tid, te, oid, ts, dd, gap in sorted(hits, key=lambda x: x[1]):
        pa, pb = ends[tid][4], starts[oid][4]
        oa, ob = ground(Hg, *foot_new(pa)[:2]), ground(Hg, *foot_new(pb)[:2])
        # 旧脚点：x 用躯干中点，y 用框底
        ta, tb = foot_new(pa)[0], foot_new(pb)[0]
        ga = ground(Hg, ta, pa['bbox'][3])
        gb = ground(Hg, tb, pb['bbox'][3])
        if not all((oa, ob, ga, gb)):
            continue
        d_new = math.hypot(ob[0] - oa[0], ob[1] - oa[1])
        d_old = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
        dby = (pb['bbox'][3] - pa['bbox'][3]) * S.H
        lim = S.MAX_STEP * min(gap, S.MAX_GAP) + 0.05
        ok_new = d_new <= lim
        bad_old = d_old > lim
        n_old_bad += bad_old
        n_new_ok += ok_new
        print('%-4d %-4d %4d   %7.2f%s %7.2f%s  %+8.1f   %d/%d'
              % (tid, oid, gap, d_old, '*' if bad_old else ' ', d_new,
                 '*' if ok_new else ' ', dby, foot_new(pa)[2], foot_new(pb)[2]))
    print('\n* = 超/在硬门线两侧。旧脚点超门 %d 例，新脚点在门内 %d 例（共 %d 例）'
          % (n_old_bad, n_new_ok, len(hits)))
    print('注：旧脚点位移与 _t_gap_unreconn 的 dd 略有出入，因为这里用躯干 x + 框底 y 精确重算，'
          '与追踪器 measure() 同口径。')


if __name__ == '__main__':
    main()
