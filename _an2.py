# -*- coding: utf-8 -*-
"""看漏检点附近的击球强度与运动量"""
import json
import numpy as np
import tune_stream as T

S = T.load()
M = sorted([tuple(x) for x in json.load(open('app_state.json', encoding='utf-8'))['p:\\tracknet\\annot.mp4']['manual']])
hits = T.hits_of(S)

spots = [(306.06, 308.62), (487.88, 489.19), (330.60, 332.07), (441.27, 444.09),
         (519.90, 520.75), (551.72, 553.21), (559.73, 560.56), (342.25, 348.25),
         (374.96, 383.60), (413.86, 416.37), (495.10, 497.90), (506.99, 509.39)]
for s, e in spots:
    print('\n=== 人工 %.2f-%.2f (%.1fs) ===' % (s, e, e - s))
    hs = [(t, r) for t, r in hits if s - 3 <= t <= e + 3]
    print('  击球:', ' '.join('%.2f(%.1f)' % (t, r) for t, r in hs))
    for t in np.arange(s - 2, e + 2, 1.0):
        m = T.motion_mean(S, t - 0.5, t + 0.5)
        print('   %7.2f mot=%.4f' % (t, m), end='')
        print()
