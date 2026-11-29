# -*- coding: utf-8 -*-
"""击球密度 + 迟滞分段（沿用 sig_algo3 思路，接到当前信号与评估）"""
import itertools

import numpy as np
import tune_stream as T
import _v7 as V

S, HITS, M = V.S, V.HITS, V.M
mt, ma = S['mt'], S['ma']
DUR = float(S['t1'])
N = int(DUR * 10)

HT = np.array([h[0] for h in HITS])
HS = np.array([h[1] for h in HITS])
MM = np.array([T.motion_mean(S, t - 0.8, t + 0.8) for t in HT])
PEAK = np.array([float(ma[max(0, np.searchsorted(mt, t - 0.5)):
                          np.searchsorted(mt, t + 0.5, side='right')].max()) for t in HT])


def density(times, win):
    t = np.arange(N) / 10.0
    idx = np.searchsorted(times, t)
    out = np.zeros(N)
    for i in range(N):
        lo = np.searchsorted(times, t[i] - win)
        hi = np.searchsorted(times, t[i] + win, side='right')
        out[i] = (hi - lo) / (2 * win)
    return t, out


def segment(P):
    m = (HS >= P['min_s']) & (MM >= P['hit_gate']) & (PEAK >= P['hit_peak'])
    times = HT[m]
    t, d = density(times, P['win'])
    segs, inside, t0, last = [], False, 0.0, 0.0
    for i, v in enumerate(d):
        x = t[i]
        if not inside:
            if v >= P['enter']:
                inside, t0, last = True, x, x
        else:
            if v >= P['stay']:
                last = x
            elif x - last >= P['min_len']:
                inside = False
                segs.append([t0, last])
    if inside:
        segs.append([t0, last])
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] <= P['merge_gap']:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out = []
    for a, b in merged:
        na = times[(times >= a - P['search']) & (times <= a + P['search'])]
        nb = times[(times >= b - P['search']) & (times <= b + P['search'])]
        s0 = (na.min() if len(na) else a) - P['pre']
        e0 = (nb.max() if len(nb) else b) + P['post']
        if e0 - s0 < P['min_dur']:
            continue
        out.append([max(0.0, s0), min(DUR, e0)])
    res = []
    for s0, e0 in out:
        if res and s0 <= res[-1][1]:
            res[-1][1] = max(res[-1][1], e0)
        else:
            res.append([s0, e0])
    return [dict(start=round(a, 2), end=round(b, 2), hits=0, motion=0) for a, b in res]


BASE = dict(min_s=1.0, hit_gate=0.030, hit_peak=0.035, win=1.5, enter=0.75, stay=0.4,
            min_len=0.8, merge_gap=1.0, search=2.5, pre=0.25, post=1.0, min_dur=1.2)

if __name__ == '__main__':
    rows = []
    for win, en, hg in itertools.product((1.2, 1.5, 2.0), (0.6, 0.75, 0.9), (0.028, 0.032, 0.036)):
        P = dict(BASE)
        P.update(win=win, enter=en, hit_gate=hg)
        e = V.evaluate(segment(P))
        sc = e['hit'] * 2 - e['miss'] - 2 * e['split'] - 1.5 * e['merged'] - e['fp'] / 25
        rows.append((sc, (win, en, hg), e))
    rows.sort(key=lambda r: -r[0])
    for sc, k, e in rows[:10]:
        print('%.1f win=%.1f enter=%.2f hg=%.3f | %s' % (sc, *k, e))
    print()
    print(V.evaluate(segment(dict(BASE)), verbose=True))
