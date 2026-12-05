# -*- coding: utf-8 -*-
import numpy as np
import sys
sys.path.insert(0, r'P:\tracknet')
import _vh_tn_land as M

for csv, off in [(r'P:\tracknet\_vh_land\pred_1216.csv', 9.0), (r'P:\tracknet\_vh_land\pred_4367.csv', 40.5)]:
    xs, ys, vs, _ = M.load_csv(csv)
    segs = M.clean(xs, ys, vs)
    print('==', csv)
    for s in segs:
        f = np.array([p[0] for p in s], float) / 30.0 + off
        x = np.array([p[1] for p in s])
        y = np.array([p[2] for p in s])
        sp = np.hypot(np.gradient(x), np.gradient(y))
        print('  n=%2d  %6.2f-%6.2f  (%4.0f,%4.0f)->(%4.0f,%4.0f) vmed=%4.0f vend=%4.0f yend=%4.0f'
              % (len(s), f[0], f[-1], x[0], y[0], x[-1], y[-1], np.median(sp), sp[-1], y[-1]))
