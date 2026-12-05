# -*- coding: utf-8 -*-
"""逐击球点运动量门控的可分性"""
import csv

import numpy as np

MANUAL = r'P:\tracknet\sig\manual.csv'
HITS = r'P:\tracknet\sig\audio_hits.csv'
ACT = r'P:\tracknet\out10m\activity.csv'


def smooth(x, k=5):
    ker = np.ones(k) / k
    return np.convolve(np.pad(x, (k // 2, k // 2), mode='edge'), ker, mode='valid')[:len(x)]


manual = [(float(r['start_s']), float(r['end_s'])) for r in
          csv.DictReader(open(MANUAL, encoding='utf-8-sig'))]
hits = np.array([(float(r['t']), float(r['strength'])) for r in
                 csv.DictReader(open(HITS))])
rows = list(csv.DictReader(open(ACT)))
mt = np.array([float(r['t_rel']) for r in rows])
ma = smooth(np.array([float(r['act']) for r in rows]))


def mot(a, b):
    m = (mt >= a) & (mt <= b)
    return float(ma[m].mean()) if m.any() else 0.0


labs = []
feats = []
for t, s in hits:
    verbose = mot(t - 0.8, t + 0.8)
    wide = mot(t - 2.5, t + 2.5)
    pre = mot(t - 4.0, t - 1.2)
    post = mot(t + 1.2, t + 4.0)
    bg = max(pre, post)
    inl = any(s0 - 0.3 <= t <= e0 + 0.3 for s0, e0 in manual)
    labs.append(inl)
    feats.append((verbose, wide, bg, verbose / max(1e-6, bg)))
feats = np.array(feats)
labs = np.array(labs)
print('击球点 %d，其中人工回合内 %d' % (len(labs), labs.sum()))

for j, name in enumerate(['v(±0.8s)', 'wide(±2.5s)', 'bg(1.2-4s)', 'v/bg']):
    a, b = feats[labs, j], feats[~labs, j]
    print('%-10s in p10/50/90=%s   out p10/50/90=%s' %
          (name, np.round(np.percentile(a, [10, 50, 90]), 3),
           np.round(np.percentile(b, [10, 50, 90]), 3)))

print('\n阈值扫描（保留 hit 时）：thr   保留内/真  保留外/假   可信度')
for thr in np.arange(0.030, 0.056, 0.004):
    keep = feats[:, 0] >= thr
    tp = np.sum(keep & labs)
    fp = np.sum(keep & ~labs)
    fn = np.sum(~keep & labs)
    print('  %.3f   %3d/%3d   %3d/%3d    %.2f   (漏 %.0f%%)' %
          (thr, tp, labs.sum(), fp, (~labs).sum(), tp / max(1, tp + fp),
           100 * fn / max(1, labs.sum())))

print('\n若同时要求 v>=thr 且 v/bg>=1.0：')
for thr in np.arange(0.030, 0.050, 0.004):
    keep = (feats[:, 0] >= thr) & (feats[:, 3] >= 1.0)
    tp = np.sum(keep & labs); fp = np.sum(keep & ~labs)
    print('  %.3f  tp=%3d/%3d fp=%3d/%3d 可信度=%.2f' %
          (thr, tp, labs.sum(), fp, (~labs).sum(), tp / max(1, tp + fp)))

print('\n447-452s 各击球点 v(±0.8s):')
for (t, s), v, w in zip(hits, feats[:, 0], feats[:, 1]):
    if 447 <= t <= 452:
        print('  %.2f str=%.2f v=%.4f wide=%.4f' % (t, s, v, w))
