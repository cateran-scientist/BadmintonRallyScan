# -*- coding: utf-8 -*-
"""补充统计：限人工标注区间内的检测率/精度，逐回合表现"""
import json
import numpy as np

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
s = st[KEY]


def tv(x):
    return float(x) if isinstance(x, (int, float)) else float(x[0])


H = np.array(sorted(tv(h) for h in s['hits']))
A = np.array(sorted(tv(h) for h in s['auto_hits']))
t0, t1 = H.min() - 0.5, H.max() + 0.5
Ai = A[(A >= t0) & (A <= t1)]
print('manual %d, auto in span %d (auto total %d)' % (len(H), len(Ai), len(A)))
for tol in (0.3, 0.5, 0.75, 1.0):
    rec = np.mean([np.min(np.abs(A - h)) <= tol for h in H])
    pre = np.mean([np.min(np.abs(H - a)) <= tol for a in Ai])
    print('tol %.2f  detect_rate %.2f  precision %.2f' % (tol, rec, pre))

# 逐个“人工回合”看检测率
mans = sorted([tuple(x) for x in s['manual']])
print('\nidx  span              hits  matched(<0.5)')
for i, (a, b) in enumerate(mans, 1):
    hs = [h for h in H if a - 0.6 <= h <= b + 0.6]
    ok = sum(1 for h in hs if np.min(np.abs(A - h)) <= 0.5)
    print('%3d %7.2f-%7.2f  %2d    %2d %s' % (i, a, b, len(hs), ok, '' if ok == len(hs) else '<<'))

# 漏检的 33 个：最近的机标点距离
miss = [h for h in H if np.min(np.abs(A - h)) > 0.5]
print('\n漏检 %d 个，最近机标距离 p10/50/90' % len(miss),
      np.percentile([np.min(np.abs(A - h)) for h in miss], [10, 50, 90]).round(2))
print('漏检时刻:', [round(h, 1) for h in miss])
