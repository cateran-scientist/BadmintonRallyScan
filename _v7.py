# -*- coding: utf-8 -*-
"""v7 判据实验台：分段 + 多维度评估"""
import json
import numpy as np
import tune_stream as T

S = T.load()
HITS = T.hits_of(S)
st = json.load(open('app_state.json', encoding='utf-8'))['p:\\tracknet\\annot.mp4']
_M = sorted([tuple(x) for x in st['manual']])
M = []
for s, e in _M:
    if M and s <= M[-1][1] + 0.05:
        M[-1][1] = max(M[-1][1], e)
    else:
        M.append([s, e])
M = [tuple(x) for x in M]


def mm(t):
    return T.motion_mean(S, t - 0.8, t + 0.8)


def segment(hits, P):
    times = [h[0] for h in hits]
    strong = [(t, s) for t, s in hits if mm(t) >= P['hit_gate']]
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
        pieces, piece = [], [c[0]]
        for h in c[1:]:
            if h[0] - piece[-1][0] > P['split_gap'] and \
                    T.motion_mean(S, piece[-1][0] + 0.3, h[0] - 0.3) < P['split_motion']:
                pieces.append(piece)
                piece = [h]
            else:
                piece.append(h)
        pieces.append(piece)
        for p in pieces:
            p = extend(p, times, P)
            if len(p) < P['min_hits'] or p[-1][0] - p[0][0] < P['min_span']:
                continue
            if not any(mm(t) >= P['hit_gate'] for t, _ in p):
                continue
            mot = T.motion_mean(S, p[0][0], p[-1][0])
            if mot < P['seg_motion']:
                continue
            segs.append(mk(p[0][0] - P['pre'], p[-1][0] + P['post'], len(p), mot))
    # 合并重叠
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] <= out[-1]['end']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
            out[-1]['duration'] = round(out[-1]['end'] - out[-1]['start'], 2)
        else:
            out.append(s)
    return out


def mk(a, b, nh, mot):
    return dict(start=round(max(0, a), 2), end=round(min(S['t1'], b), 2),
                hits=nh, motion=round(mot, 4))


def extend(p, times, P):
    p = list(p)
    i = times.index(p[0][0])
    while i - 1 >= 0:
        t = times[i - 1]
        if p[0][0] - t > P['trim'] or mm(t) < P['edge_gate']:
            break
        p.insert(0, (t, 0.0))
        i -= 1
    while len(p) >= 3 and p[-1][0] - p[-2][0] > P['trim']:
        p.pop()
    while len(p) >= 3 and p[1][0] - p[0][0] > P['trim']:
        p.pop(0)
    if p[-1][0] in times:
        j = times.index(p[-1][0])
        while j + 1 < len(times):
            t = times[j + 1]
            if t - p[-1][0] > P['trim'] or mm(t) < P['edge_gate']:
                break
            p.append((t, 0.0))
            j += 1
    return p


def ov(a, b, c, e):
    return max(0.0, min(b, e) - max(a, c))


def evaluate(segs, verbose=False):
    miss, split, hitn = [], [], 0
    ds, de = [], []
    for i, (s, e) in enumerate(M):
        ovs = [(ov(s, e, g['start'], g['end']), k) for k, g in enumerate(segs)]
        good = [(v, k) for v, k in ovs if v >= 0.45]
        if not good:
            miss.append((i, s, e))
            continue
        good.sort(reverse=True)
        if len(good) >= 2 and good[1][0] >= 0.6:
            split.append((i, s, e, [segs[k] for _, k in good]))
            continue
        hitn += 1
        g = segs[good[0][1]]
        ds.append(g['start'] - s)
        de.append(g['end'] - e)
    merged = []
    for g in segs:
        n = sum(1 for s, e in M if ov(g['start'], g['end'], s, e) >= 0.45)
        if n >= 2:
            merged.append(g)
    fp = 0.0
    for g in segs:
        cov = sum(ov(g['start'], g['end'], s, e) for s, e in M)
        fp += max(0.0, (g['end'] - g['start']) - cov)
    tot = sum(g['end'] - g['start'] for g in segs)
    res = dict(nseg=len(segs), hit=hitn, miss=len(miss), split=len(split), merged=len(merged),
               fp=round(fp, 1), fp_pct=round(100 * fp / max(1, tot), 1), total=round(tot, 1),
               ds=round(float(np.mean(np.abs(ds))), 2) if ds else 0,
               de=round(float(np.mean(np.abs(de))), 2) if de else 0)
    if verbose:
        print('  漏检:', [(i + 1, round(s, 1), round(e, 1)) for i, s, e in miss])
        print('  切分:', [(i + 1, round(s, 1), round(e, 1), [(g['start'], g['end']) for g in gs])
                        for i, s, e, gs in split])
        print('  合并:', [(g['start'], g['end'], g['hits']) for g in merged])
    return res


BASE = dict(hit_gate=0.034, edge_gate=0.013, gap=5.2, split_gap=2.8, split_motion=0.034,
            min_hits=2, min_span=1.2, seg_motion=0.032, pre=0.4, post=1.4, trim=1.8)

if __name__ == '__main__':
    variants = {
        'v6 现状': dict(),
        'gap4.2+P25/95': dict(gap=4.2, split_gap=4.2, pre=0.25, post=0.95),
        'gap4.2 无motion切分': dict(gap=4.2, split_gap=99, pre=0.25, post=0.95),
        'gap4.4 无motion切分': dict(gap=4.4, split_gap=99, pre=0.25, post=0.95),
    }
    for name, over in variants.items():
        P = dict(BASE)
        P.update(over)
        segs = segment(HITS, P)
        r = evaluate(segs)
        print('%-20s %s' % (name, r))
