# -*- coding: utf-8 -*-
import numpy as np
import sys
sys.path.insert(0, r'P:\tracknet')
import _vh_land_v3 as V

xs, ys, vs = V.load_csv(r'P:\tracknet\_vh_land\pred_4367.csv')
trs = V.build_tracks(xs, ys, vs)
tr = trs[1]
fr = np.array([p[0] for p in tr], float)
x = np.array([p[1] for p in tr], float)
y = np.array([p[2] for p in tr], float)
n = len(x)
k = min(12, n - 1)
sp = np.zeros(n)
for i in range(k, n):
    sp[i] = ((x[i] - x[i - k]) ** 2 + (y[i] - y[i - k]) ** 2) ** 0.5 / (k / 30.0)
sp[:k] = sp[k]
for i in range(n - 25, n):
    print('  i=%2d t=%6.2f (%4.0f,%4.0f) sp=%5.0f quiet=%s' % (i, fr[i] / 30 + 40.5, x[i], y[i], sp[i], bool(sp[i] < 90 and y[i] > 600)))
