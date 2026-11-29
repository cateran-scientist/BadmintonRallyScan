# -*- coding: utf-8 -*-
"""v9：全部击球点成链（严格间隔）+ 强度/运动量校验"""
import numpy as np
import tune_stream as T
import _v7 as V

S, HITS, M = V.S, V.HITS, V.M


def mm(t):
    return T.motion_mean(S, t - 0.8, t + 0.8)


def segment(P):
    chains, cur = [], []
    for h in HITS:
        if cur and h[0] - cur[-1][0] > P['core_gap']:
            chains.append(cur)
            cur = []
        cur.append(h)
    if cur:
        chains.append(cur)
    segs = []
    for c in chains:
        if len(c) < P['min_hits']:
            continue
        ns = sum(1 for t, s in c if s >= P['strong_s'] and mm(t) >= P['hit_gate'])
        if ns < P['min_strong']:
            continue
        a, b = c[0][0], c[-1][0]
        if b - a < P['min_span']:
            continue
        mot = T.motion_mean(S, a, b)
        if mot < P['core_motion']:
            continue
        segs.append(dict(start=round(max(0, a - P['pre']), 2),
                         end=round(min(S['t1'], b + P['post']), 2),
                         hits=len(c), motion=round(mot, 4)))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] <= out[-1]['end']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
        else:
            out.append(s)
    return out


BASE = dict(core_gap=2.6, min_hits=2, min_strong=2, strong_s=1.5, hit_gate=0.030,
            min_span=0.8, core_motion=0.038, pre=0.25, post=1.0)

if __name__ == '__main__':
    for name, over in [
        ('base', {}),
        ('ms1', dict(min_strong=1)),
        ('gap3.0', dict(core_gap=3.0)),
        ('gap2.2', dict(core_gap=2.2)),
        ('mot.034', dict(core_motion=0.034)),
        ('mot.044', dict(core_motion=0.044)),
        ('strong1.2', dict(strong_s=1.2)),
        ('gap2.2 mot.034', dict(core_gap=2.2, core_motion=0.034)),
    ]:
        P = dict(BASE)
        P.update(over)
        segs = segment(P)
        r = V.evaluate(segs)
        print('%-16s %s' % (name, r))
    P = dict(BASE)
    segs = segment(P)
    print(V.evaluate(segs, verbose=True))
