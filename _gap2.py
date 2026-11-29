# -*- coding: utf-8 -*-
"""对比"真回合内的击球空档"与"两个回合之间的空档"的运动量差异"""
import pickle

import numpy as np

D = pickle.load(open('sig/run_cur.pkl', 'rb'))
MT, MN = D['mt'], D['mn']
core = D['core']

MANUAL = [
    (151.93, 166.65), (178.66, 187.89), (199.31, 216.49), (226.03, 237.04),
    (245.59, 248.47), (255.33, 259.06), (267.51, 277.96), (287.5, 293.4),
    (306.06, 308.62), (315.79, 322.71), (330.6, 332.07), (342.25, 348.25),
    (358.02, 368.32), (374.96, 383.6), (390.88, 396.43), (424.53, 432.71),
    (441.27, 444.09), (453.85, 455.79), (465.55, 467.83), (495.1, 497.9),
    (506.99, 509.39), (527.93, 533.58), (551.72, 553.21), (570.45, 592.36),
]


def mean_mot(a, b):
    i0 = int(np.searchsorted(MT, a))
    i1 = int(np.searchsorted(MT, b))
    if i1 <= i0:
        return 0.0
    return float(MN[i0:i1].mean())


def inside(t):
    return any(a <= t <= b for a, b in MANUAL)


print('%6s %6s %6s %7s %7s  %s' % ('gap', 't1', 't2', 'meanmot', 'minmot', '位置'))
rows = []
for i in range(len(core) - 1):
    t1, t2 = core[i][0], core[i + 1][0]
    g = t2 - t1
    if g < 2.8:
        continue
    a, b = t1 + 0.4, t2 - 0.4
    i0, i1 = int(np.searchsorted(MT, a)), int(np.searchsorted(MT, b))
    seg = MN[i0:i1] if i1 > i0 else np.zeros(1)
    rows.append((g, t1, t2, float(seg.mean()), float(seg.min()), inside((t1 + t2) / 2)))
rows.sort(reverse=True)
for g, t1, t2, mm, mn_, ins in rows:
    print('%6.2f %6.1f %6.1f %7.4f %7.4f  %s' % (g, t1, t2, mm, mn_, '回合内' if ins else '回合间'))
