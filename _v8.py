# -*- coding: utf-8 -*-
"""v8：严格核心簇 + 边界扩展 + 运动量校验"""
import json
import numpy as np
import tune_stream as T
import _v7 as V

S, HITS, M = V.S, V.HITS, V.M


def mm(t):
    return T.motion_mean(S, t - 0.8, t + 0.8)


def segment(P):
    strong = [(t, s) for t, s in HITS if mm(t) >= P['hit_gate']]
    cores, cur = [], []
    for h in strong:
        if cur and h[0] - cur[-1][0] > P['core_gap']:
            cores.append(cur)
            cur = []
        cur.append(h)
    if cur:
        cores.append(cur)
    times = [h[0] for h in HITS]
    segs = []
    for c in cores:
        if len(c) < P['min_hits']:
            continue
        p = list(c)
        # 向左吸收弱击球（发球）
        i = times.index(p[0][0])
        while i - 1 >= 0:
            t = times[i - 1]
            if p[0][0] - t > P['edge_span'] or mm(t) < P['edge_gate']:
                break
            p.insert(0, (t, 0.0))
            i -= 1
        # 向右吸收
        j = times.index(p[-1][0])
        while j + 1 < len(times):
            t = times[j + 1]
            if t - p[-1][0] > P['edge_span'] or mm(t) < P['edge_gate']:
                break
            p.append((t, 0.0))
            j += 1
        a = p[0][0] - P['pre']
        b = p[-1][0] + P['post']
        if b - a < P['min_span']:
            continue
        mot = T.motion_mean(S, p[0][0], p[-1][0])
        if mot < P['seg_motion']:
            continue
        # 核心区（首末强击球之间）也要够活跃
        mot2 = T.motion_mean(S, c[0][0], c[-1][0])
        if mot2 < P['core_motion']:
            continue
        segs.append(dict(start=round(max(0, a), 2), end=round(min(S['t1'], b), 2),
                         hits=len(p), motion=round(mot, 4)))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] <= out[-1]['end']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
        else:
            out.append(s)
    return out


if __name__ == '__main__':
    BASE = dict(hit_gate=0.032, core_gap=2.6, edge_span=2.2, edge_gate=0.013,
                seg_motion=0.030, core_motion=0.040, min_hits=2, min_span=1.0,
                pre=0.25, post=1.0)
    grid = [
        ('base', {}),
        ('core_gap3.0', dict(core_gap=3.0)),
        ('core_gap3.4', dict(core_gap=3.4)),
        ('core_mot0.045', dict(core_motion=0.045)),
        ('hitgate0.036', dict(hit_gate=0.036)),
        ('hitgate0.028', dict(hit_gate=0.028)),
        ('core3.0+mot.042', dict(core_gap=3.0, core_motion=0.042)),
    ]
    for name, over in grid:
        P = dict(BASE)
        P.update(over)
        segs = segment(P)
        r = V.evaluate(segs)
        print('%-18s %s' % (name, r))
