# -*- coding: utf-8 -*-
import numpy as np
import sys
sys.path.insert(0, r'P:\tracknet')
import _vh_land_v2 as V

for csv, off, lo, hi in [(r'P:\tracknet\_vh_land\pred_4367.csv', 40.5, 80, 140),
                         (r'P:\tracknet\_vh_land\pred_1216.csv', 9.0, 85, 125)]:
    xs, ys, vs = V.load_csv(csv)
    keep = V.supported(xs, ys, vs)
    print('==', csv)
    for i in range(lo, min(hi, len(vs))):
        d = ''
        if i > 0:
            d = 'd=(%+.0f,%+.0f)' % (xs[i] - xs[i - 1], ys[i] - ys[i - 1]) if vs[i] and vs[i - 1] else ''
        print('  f%3d t=%6.2f vis=%d keep=%d (%4.0f,%4.0f) %s'
              % (i, i / 30.0 + off, vs[i], keep[i], xs[i], ys[i], d))
