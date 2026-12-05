# -*- coding: utf-8 -*-
import numpy as np
import sys
sys.path.insert(0, r'P:\tracknet')
import _vh_land_v3 as V

for csv, off in [(r'P:\tracknet\_vh_land\pred_4367.csv', 40.5), (r'P:\tracknet\_vh_land\pred_1216.csv', 9.0)]:
    xs, ys, vs = V.load_csv(csv)
    trs = V.build_tracks(xs, ys, vs)
    print('==', csv, 'tracks', len(trs))
    for tr in trs:
        fr = np.array([p[0] for p in tr], float)
        x = np.array([p[1] for p in tr], float)
        y = np.array([p[2] for p in tr], float)
        n = len(x)
        k = min(12, n - 1)
        sp = np.zeros(n)
        for i in range(k, n):
            sp[i] = ((x[i] - x[i - k]) ** 2 + (y[i] - y[i - k]) ** 2) ** 0.5 / (k / 30.0)
        sp[:k] = sp[k]
        r = V.track_landing(tr)
        print('  n=%2d  %6.2f-%6.2f  yend=%4.0f spend=%4.0f  quietend=%s  -> %s'
              % (n, fr[0] / 30 + off, fr[-1] / 30 + off, y[-1], sp[-1], bool(sp[-1] < 90 and y[-1] > 600), r))
