# -*- coding: utf-8 -*-
"""最终方案 vs 现状：分桶对比"""
import json

import numpy as np
import _near as N
import _v7 as V

MT = N.MT
old = np.load('sig/mot_old.npy')
near = np.load('sig/mot_near.npy')


def sm(a):
    k = np.ones(5) / 5
    return np.convolve(a, k, mode='same')


O, R = sm(old), sm(near)


def pk(arr, t, s=0.5):
    i0 = np.searchsorted(MT, t - s)
    i1 = np.searchsorted(MT, t + s, side='right')
    return float(arr[i0:i1].max()) if i1 > i0 else 0.0


PO = {t: pk(O, t) for t, _ in V.HITS}
PR = {t: pk(R, t) for t, _ in V.HITS}

P = dict(A=0.030, B=0.060, C=0.018, es=1.6, post=0.90, pre=0.25)


def build():
    strong = [(t, s) for t, s in V.HITS
              if s >= 1.10 and (PR[t] >= P['A'] or (PO[t] >= P['B'] and PR[t] >= P['C']))]
    cl, cur = [], []
    for h in strong:
        if cur and h[0] - cur[-1][0] > 4.6:
            cl.append(cur)
            cur = []
        cur.append(h)
    if cur:
        cl.append(cur)
    times = [h[0] for h in V.HITS]
    segs = []
    for c in cl:
        if len(c) < 2:
            continue
        a, b = c[0][0], c[-1][0]
        i = times.index(a)
        while i - 1 >= 0:
            t = times[i - 1]
            if a - t > P['es'] or PR[t] < 0.010:
                break
            a = t
            i -= 1
        j = times.index(b)
        while j + 1 < len(times):
            t = times[j + 1]
            if t - b > P['es'] or PR[t] < 0.010:
                break
            b = t
            j += 1
        if b - a < 0.6:
            continue
        segs.append(dict(start=round(max(0, a - P['pre']), 2),
                         end=round(min(V.S['t1'], b + P['post']), 2), hits=len(c)))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] - out[-1]['end'] <= 1.0:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
        else:
            out.append(s)
    return out


def buckets(segs, name):
    print('\n== %s（%d 段）==' % (name, len(segs)))
    groups = {}
    for s, e in V.M:
        d = e - s
        best, bv = None, 0
        for g in segs:
            v = max(0, min(e, g['end']) - max(s, g['start']))
            if v > bv:
                bv, best = v, g
        ok = bv >= max(0.45, 0.3 * d)
        k = '>=8s' if d >= 8 else ('4-8s' if d >= 4 else ('2-4s' if d >= 2 else '<2s'))
        o = groups.setdefault(k, [0, 0, [], []])
        o[0] += 1
        o[1] += ok
        if ok:
            o[2].append(abs(best['start'] - s))
            o[3].append(abs(best['end'] - e))
    for k in ('>=8s', '4-8s', '2-4s', '<2s'):
        if k in groups:
            tot, ok, ds, de = groups[k]
            print('  %-5s %2d/%2d   起点误差中位 %.2fs  终点误差中位 %.2fs' % (
                k, ok, tot, np.median(ds) if ds else 0, np.median(de) if de else 0))


if __name__ == '__main__':
    st = json.load(open('app_state.json', encoding='utf-8'))
    key = [k for k in st if isinstance(st[k], dict)][0]
    cur = [dict(start=g['start'], end=g['end']) for g in st[key]['auto']]
    buckets(cur, '现状')
    new = build()
    buckets(new, '新版')
    print('\n新版分段:')
    for g in new:
        print('  %7.2f-%7.2f %5.2fs hits=%d' % (g['start'], g['end'], g['end'] - g['start'], g['hits']))
