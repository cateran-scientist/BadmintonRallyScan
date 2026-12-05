# -*- coding: utf-8 -*-
"""诊断：2nd_large@floor3/K1.6 下没被覆盖的拍，音频特征到底什么样。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_front import (FP, load_marks, band_levels, rises_of, events, coverage,
                         coverage_sym, density, ROOT, SR, WIN, HOP)

marks = load_marks()
spec = np.load(os.path.join(ROOT, 'sig', 'vp5_spec.npy'))
lv, f, pw = band_levels(spec)
rb = rises_of(lv)
n = spec.shape[0]

r2s = np.sort(rb, axis=1)[:, 1]     # 第 2 小（现状）
r2l = np.sort(rb, axis=1)[:, 2]     # 第 2 大
rmx = rb.max(axis=1)
rhf = rb[:, 3]

evs = events(r2l, 1.6, 3.0)
et = np.array([e[0] for e in evs])
cov, h = coverage(evs, marks)
print('基线 2nd_large floor=3 K=1.6：覆盖 %d/90，事件 %d' % (h, len(evs)))

print('\n未覆盖的拍（[m-0.6, m+0.1] 内没有任何事件）：')
print('%8s %8s %8s %8s %8s %8s' % ('mark', '2nd小', '2nd大', 'max', 'hf', '窗内2nd大max'))
miss = []
for m in marks:
    w = (et >= m - 0.6) & (et <= m + 0.1)
    if w.any():
        continue
    miss.append(m)
    i0 = max(1, int((m - 0.6) * FP))
    i1 = min(n - 1, int((m + 0.1) * FP))
    print('%8.2f %8.1f %8.1f %8.1f %8.1f %10.1f'
          % (m, r2s[i0:i1].max(), r2l[i0:i1].max(), rmx[i0:i1].max(),
             rhf[i0:i1].max(), r2l[i0:i1].max()))

print('\n全部 90 拍在 [m-0.6, m+0.1] 的窗口最大抬升分布（分位数）：')
for nm, arr in (('2nd小', r2s), ('2nd大', r2l), ('max', rmx), ('hf', rhf)):
    wmax = [arr[max(1, int((m - 0.6) * FP)):min(n - 1, int((m + 0.1) * FP))].max() for m in marks]
    wmax = np.array(wmax)
    print('  %-5s p5 %.1f  p10 %.1f  p25 %.1f  p50 %.1f  （>=3dB: %.0f%%, >=4dB: %.0f%%）'
          % (nm, *np.percentile(wmax, [5, 10, 25, 50]),
             100 * (wmax >= 3).mean(), 100 * (wmax >= 4).mean()))

# 放宽窗到 [m-0.65, m+0.15] 再试几个低门槛
print('\n放宽参数网格（窗 [m-0.65, m+0.15]）：')
def cov2(evs):
    et = np.array([e[0] for e in evs]) if evs else np.array([])
    h2 = sum(1 for m in marks if len(et) and np.any((et >= m - 0.65) & (et <= m + 0.15)))
    return h2

for nm, rise in (('2nd大', r2l), ('max', rmx)):
    for floor in (1.5, 2.0, 2.5, 3.0):
        for K in (1.2, 1.4, 1.6, 2.0):
            e2 = events(rise, K, floor)
            dm, inmark = density(e2, marks)
            print('  %-4s floor=%.1f K=%.1f  命中 %2d/90  区间内事件 %3d  全片密度 %.0f/min'
                  % (nm, floor, K, cov2(e2), inmark, dm))

# OR 规则：2nd大 或 (max>=fM 且 hf>=fH)
print('\nOR 复合规则：2nd大(3,1.6) 或 max>=fM 且 hf>=fH：')
base = events(r2l, 1.6, 3.0)
bt = set(round(e[0], 3) for e in base)
for fM in (2.5, 3.0, 4.0):
    for fH in (2.0, 3.0):
        extra = []
        for k in np.flatnonzero((rmx >= fM) & (rhf >= fH)):
            t = (k * HOP + WIN / 2) / SR
            if any(abs(t - u) < 0.21 for u in ()):
                continue
            extra.append((t, rmx[k], int(k)))
        # 210ms 合并：排序后走一遍
        extra.sort()
        merged, last = [], -9.0
        for e in extra:
            if e[0] - last < 0.21:
                if e[1] > merged[-1][1]:
                    merged[-1] = e
            else:
                merged.append(e)
                last = e[0]
        allt = sorted(bt | set(round(e[0], 3) for e in merged))
        h3 = sum(1 for m in marks if np.any((allt_arr := np.array(allt)) >= m - 0.65) and np.any((allt_arr <= m + 0.15)))
        # 重新算窗口命中（上面写法有错，直接重算）
        ta = np.array(allt)
        h3 = sum(1 for m in marks if np.any((ta >= m - 0.65) & (ta <= m + 0.15)))
        print('  fM=%.1f fH=%.1f  命中 %2d/90  事件 %d' % (fM, fH, h3, len(allt)))
