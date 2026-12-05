# -*- coding: utf-8 -*-
"""运动量在回合内/外的分布，看可分性"""
import _v7 as V
import numpy as np

mt, ma = V.S['mt'], V.S['ma']
inside = np.zeros(len(mt), bool)
for s, e in V.M:
    inside[(mt >= s) & (mt <= e)] = True

# 每 0.5s 平均
step = 5
n = len(ma) // step
v = ma[:n * step].reshape(n, -1).mean(1)
t = mt[:n * step].reshape(n, -1).mean(1)
ins = inside[:n * step].reshape(n, -1).mean(1) > 0.5
print('回合内 0.5s 运动量: n=%d p10=%.3f p25=%.3f p50=%.3f p75=%.3f p90=%.3f' % (
    ins.sum(), *[np.percentile(v[ins], p) for p in (10, 25, 50, 75, 90)]))
print('回合外 0.5s 运动量: n=%d p10=%.3f p25=%.3f p50=%.3f p75=%.3f p90=%.3f' % (
    (~ins).sum(), *[np.percentile(v[~ins], p) for p in (10, 25, 50, 75, 90)]))
for thr in (0.02, 0.025, 0.03, 0.035, 0.04, 0.045):
    print(' thr=%.3f  检测率(秒)=%.0f%%  误报(秒)=%.0f%%' % (
        thr, 100 * (v[ins] >= thr).mean(), 100 * (v[~ins] >= thr).mean()))

# 连续 activity 段
print('\n连续高运动段（v>=0.030，允许 1.0s 中断）:')
mask = v >= 0.030
segs = []
i = 0
while i < n:
    if mask[i]:
        j = i
        while j < n and (mask[j] or (j + 2 < n and mask[j + 1:j + 3].any())):
            j += 1
        if t[j - 1] - t[i] >= 1.5:
            segs.append((round(t[i], 1), round(t[j - 1], 1)))
        i = j
    else:
        i += 1
print(len(segs), segs)
