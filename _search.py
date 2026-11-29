# -*- coding: utf-8 -*-
"""参数搜索：峰值门控 + 间隔切分"""
import itertools

import numpy as np
import tune_stream as T
import _v7 as V

S, HITS, M = V.S, V.HITS, V.M
mt, ma = S['mt'], S['ma']
PEAK_CACHE = {}


def peak(t, span=0.5):
    i0 = int(np.searchsorted(mt, t - span))
    i1 = int(np.searchsorted(mt, t + span, side='right'))
    return float(ma[i0:i1].max()) if i1 > i0 else 0.0


for _t, _s in HITS:
    PEAK_CACHE[_t] = peak(_t)


def build(P):
    times = [h[0] for h in HITS]
    strong = [(t, s) for t, s in HITS if s >= P['strong_s'] and PEAK_CACHE[t] >= P['strong_p']]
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
            if a - t > P['edge_span'] or PEAK_CACHE[t] < P['edge_p']:
                break
            a = t
            i -= 1
        j = times.index(b)
        while j + 1 < len(times):
            t = times[j + 1]
            if t - b > P['edge_span'] or PEAK_CACHE[t] < P['edge_p']:
                break
            b = t
            j += 1
        if b - a < P['min_span']:
            continue
        mot = T.motion_mean(S, a, b)
        if mot < P['seg_motion']:
            continue
        segs.append(dict(start=max(0, a - P['pre']), end=min(S['t1'], b + P['post']),
                         hits=len(c), motion=mot, core=(a, b)))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] - out[-1]['end'] <= P['merge_gap']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
        else:
            out.append(dict(s))
    return [dict(start=round(g['start'], 2), end=round(g['end'], 2),
                 hits=g['hits'], motion=round(g['motion'], 4)) for g in out]


def long_stats(segs):
    ds, de, ok = [], [], 0
    for s, e in M:
        if e - s < 5:
            continue
        best = max(segs, key=lambda g: max(0, min(e, g['end']) - max(s, g['start'])))
        cov = max(0, min(e, best['end']) - max(s, best['start']))
        if cov < 0.6 * (e - s):
            continue
        ok += 1
        ds.append(abs(best['start'] - s))
        de.append(abs(best['end'] - e))
    return ok, (round(float(np.mean(ds)), 2) if ds else 0), (round(float(np.mean(de)), 2) if de else 0)


BASE = dict(strong_s=1.15, strong_p=0.045, gap=3.2, min_hits=2, edge_span=2.0, edge_p=0.036,
            min_span=0.6, pre=0.25, post=1.0, merge_gap=1.5, seg_motion=0.026)

if __name__ == '__main__':
    rows = []
    for gap, sp, ss, eg in itertools.product((3.0, 3.4, 3.8), (0.042, 0.048), (1.0, 1.3), (1.4, 2.0)):
        P = dict(BASE)
        P.update(gap=gap, strong_p=sp, strong_s=ss, edge_span=eg)
        segs = build(P)
        e = V.evaluate(segs)
        score = e['hit'] * 2 - e['miss'] - 2 * e['split'] - 1.5 * e['merged'] - e['fp'] / 20
        rows.append((score, (gap, sp, ss, eg), e, long_stats(segs)))
    rows.sort(key=lambda r: -r[0])
    for sc, k, e, ls in rows[:12]:
        print('%.1f gap=%.1f sp=%.3f ss=%.1f eg=%.1f | %s | 长回合 %s' % (sc, *k, e, ls))
