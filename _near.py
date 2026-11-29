# -*- coding: utf-8 -*-
"""用近场运动量重新做分段：网格搜索"""
import itertools

import numpy as np
import tune_stream as T
import _v7 as V

MT = V.S['mt']
RAW = np.load('sig/mot_near.npy').astype(np.float64)
N = min(len(RAW), len(MT))
# 因果平滑（与 DetecJob._smooth 一致）
MA = np.empty(N)
acc = 0.0
for i in range(N):
    lo = max(0, i - 4)
    acc += RAW[i]
    if i >= 5:
        acc -= RAW[i - 5]
    MA[i] = acc / (i - lo + 1)

HITS = V.HITS
M = V.M


def peak(t, span=0.5):
    i0 = int(np.searchsorted(MT, t - span))
    i1 = int(np.searchsorted(MT, t + span, side='right'))
    return float(MA[i0:i1].max()) if i1 > i0 else 0.0


def mmean(t, span=0.8):
    i0 = int(np.searchsorted(MT, t - span))
    i1 = int(np.searchsorted(MT, t + span, side='right'))
    return float(MA[i0:i1].mean()) if i1 > i0 else 0.0


def segmean(a, b):
    i0 = int(np.searchsorted(MT, a))
    i1 = int(np.searchsorted(MT, b, side='right'))
    return float(MA[i0:i1].mean()) if i1 > i0 else 0.0


PEAK = {t: peak(t) for t, _ in HITS}
MMEAN = {t: mmean(t) for t, _ in HITS}


def segment(P):
    times = [h[0] for h in HITS]
    strong = [(t, s) for t, s in HITS if s >= P['strong_s'] and PEAK[t] >= P['core_peak']]
    chains, cur = [], []
    for h in strong:
        if cur and h[0] - cur[-1][0] > P['gap']:
            chains.append(cur)
            cur = []
        cur.append(h)
    if cur:
        chains.append(cur)
    segs = []
    for c in chains:
        if len(c) < P['min_hits']:
            continue
        a, b = c[0][0], c[-1][0]
        i = times.index(a)
        while i - 1 >= 0:
            t = times[i - 1]
            if a - t > P['edge_span'] or PEAK[t] < P['edge_peak']:
                break
            a = t
            i -= 1
        j = times.index(b)
        while j + 1 < len(times):
            t = times[j + 1]
            if t - b > P['edge_span'] or PEAK[t] < P['edge_peak']:
                break
            b = t
            j += 1
        if b - a < P['min_span']:
            continue
        mot = segmean(a, b)
        if mot < P['seg_motion']:
            continue
        segs.append(dict(start=max(0, a - P['pre']), end=min(V.S['t1'], b + P['post']),
                         hits=len(c), motion=mot))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] - out[-1]['end'] <= P['merge_gap']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
        else:
            out.append(dict(s))
    return [dict(start=round(g['start'], 2), end=round(g['end'], 2),
                 hits=g['hits'], motion=round(g['motion'], 4)) for g in out]


BASE = dict(strong_s=1.1, core_peak=0.030, gap=2.5, min_hits=2, edge_span=2.0,
            edge_peak=0.022, min_span=0.6, pre=0.25, post=0.95, merge_gap=1.2,
            seg_motion=0.012)

if __name__ == '__main__':
    rows = []
    for cp, gap, ep, sm in itertools.product((0.026, 0.030, 0.034), (2.4, 3.0, 3.6),
                                             (0.018, 0.022, 0.026), (0.010, 0.014)):
        P = dict(BASE)
        P.update(core_peak=cp, gap=gap, edge_peak=ep, seg_motion=sm)
        e = V.evaluate(segment(P))
        sc = e['hit'] * 2 - e['miss'] - 2 * e['split'] - 1.5 * e['merged'] - e['fp'] / 25
        rows.append((sc, (cp, gap, ep, sm), e))
    rows.sort(key=lambda r: -r[0])
    for sc, k, e in rows[:12]:
        print('%.1f cp=%.3f gap=%.1f ep=%.3f sm=%.3f | %s' % (sc, *k, e))
    print()
    print(V.evaluate(segment(dict(BASE)), verbose=True))
