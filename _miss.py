# -*- coding: utf-8 -*-
"""看漏检回合里的击球特征"""
import json
import numpy as np
import _v7 as V

MT = V.S['mt']
near = np.load('sig/mot_near.npy')[:len(MT)]
old = np.load('sig/mot_old.npy')[:len(MT)]
k = np.ones(5) / 5
N = np.convolve(near, k, mode='same')
A = np.convolve(old, k, mode='same')


def pk(arr, t, s=0.5):
    i0 = np.searchsorted(MT, t - s)
    i1 = np.searchsorted(MT, t + s, side='right')
    return float(arr[i0:i1].max()) if i1 > i0 else 0.0


segs = json.load(open('sig/test_result.json', encoding='utf-8'))
AUTO = [(g['start'], g['end']) for g in segs['auto']]
print('idx  manual              matched  hits(near/all/strength)')
for i, (s, e) in enumerate(V.M, 1):
    ok = any(min(e, b) - max(s, a) > 0.4 for a, b in AUTO)
    hs = [(t, round(st, 2), round(pk(N, t), 3), round(pk(A, t), 3))
          for t, st in V.HITS if s - 0.5 <= t <= e + 0.5]
    print('%3d %7.2f-%7.2f %s  %s' % (i, s, e, 'OK ' if ok else 'MISS', hs))
