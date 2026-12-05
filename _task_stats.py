# -*- coding: utf-8 -*-
"""统计人工击球 vs 机标击球的匹配率与击球间隔分布（给「改进机标算法」任务文件用）"""
import json
import collections
import numpy as np

STATE = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in STATE if k.lower().endswith('annot.mp4')][0]
s = STATE[KEY]

def tv(x):
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        return float(x.get('t', x.get('time', 0)))
    return float(x[0])


H = np.array(sorted(tv(h) for h in s['hits']))
A = np.array(sorted(tv(h) for h in s['auto_hits']))
print('sample hits', s['hits'][:3], 'sample auto_hits', s['auto_hits'][:3])
print('manual', len(H), 'auto', len(A), 'until', s['detectedUntil'],
      'span', H.min(), H.max())

for tol in (0.25, 0.35, 0.5, 0.75, 1.0):
    d = np.array([np.min(np.abs(A - h)) for h in H])
    print('tol %.2f detect_rate %.3f missing %d' % (tol, (d <= tol).mean(), (d > tol).sum()))

idx = [int(np.argmin(np.abs(A - h))) for h in H]
off = A[idx] - H
print('offset p10/50/90', np.percentile(off, [10, 50, 90]).round(2))

iv = np.diff(H)
print('interval n', len(iv), 'min', round(float(iv.min()), 2),
      'p5/25/50/75/95', np.percentile(iv, [5, 25, 50, 75, 95]).round(2),
      'max', round(float(iv.max()), 2))
print('hist', collections.Counter((np.round(iv * 2) / 2).tolist()).most_common(12))
for th in (0.8, 1.0, 1.2, 1.6, 2.0, 2.5):
    print('frac interval < %.1f : %.3f' % (th, (iv < th).mean()))

# 人工标记是否落在机标回合内
auto = [(g['start'], g['end']) for g in s['auto']]
inside = sum(1 for t in H if any(a <= t <= b for a, b in auto))
print('manual hits inside auto rallies: %d/%d' % (inside, len(H)))
# 机标命中里有多少“附近没有人工击球”（误报）
d2 = np.array([np.min(np.abs(H - a)) for a in A])
for tol in (0.35, 0.5, 0.75):
    print('auto hits with no manual within %.2f: %d/%d' % (tol, int((d2 > tol).sum()), len(A)))
