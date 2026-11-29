# -*- coding: utf-8 -*-
"""v10：以"运动峰值"作为击球真实性的主判据"""
import numpy as np
import tune_stream as T
import _v7 as V

S, HITS, M = V.S, V.HITS, V.M
mt, ma = S['mt'], S['ma']


def peak(t, span):
    i0 = int(np.searchsorted(mt, t - span))
    i1 = int(np.searchsorted(mt, t + span, side='right'))
    return float(ma[i0:i1].max()) if i1 > i0 else 0.0


def run(P):
    core = [(t, s) for t, s in HITS if s >= P['min_strength'] and peak(t, P['peak_span']) >= P['peak']]
    clusters, cur = [], []
    for h in core:
        if cur and h[0] - cur[-1][0] > P['gap']:
            clusters.append(cur)
            cur = []
        cur.append(h)
    if cur:
        clusters.append(cur)
    times = [h[0] for h in HITS]
    segs = []
    for c in clusters:
        if len(c) < P['min_hits']:
            continue
        a, b = c[0][0], c[-1][0]
        # 边缘吸收弱击球（发球/软挡）
        i = times.index(a)
        while i - 1 >= 0:
            t = times[i - 1]
            if a - t > P['edge_span'] or peak(t, P['peak_span']) < P['edge_peak']:
                break
            a = t
            i -= 1
        j = times.index(b)
        while j + 1 < len(times):
            t = times[j + 1]
            if t - b > P['edge_span'] or peak(t, P['peak_span']) < P['edge_peak']:
                break
            b = t
            j += 1
        if b - a < P['min_span']:
            continue
        segs.append(dict(start=round(max(0, a - P['pre']), 2),
                         end=round(min(S['t1'], b + P['post']), 2),
                         hits=len(c), motion=round(T.motion_mean(S, a, b), 4)))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] <= out[-1]['end'] + P['merge_gap']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
        else:
            out.append(s)
    return out


BASE = dict(min_strength=1.25, peak=0.048, peak_span=0.5, gap=2.4, min_hits=2,
            edge_span=2.0, edge_peak=0.038, min_span=0.9, pre=0.25, post=1.0, merge_gap=0.0)

if __name__ == '__main__':
    for name, over in [
        ('base', {}),
        ('peak.042', dict(peak=0.042)),
        ('peak.054', dict(peak=0.054)),
        ('gap3.0', dict(gap=3.0)),
        ('edge1.5', dict(edge_span=1.5)),
        ('merge0.6', dict(merge_gap=0.6)),
        ('st1.0', dict(min_strength=1.0)),
    ]:
        P = dict(BASE)
        P.update(over)
        segs = run(P)
        print('%-12s %s' % (name, V.evaluate(segs)))
    print()
    print(V.evaluate(run(dict(BASE)), verbose=True))
