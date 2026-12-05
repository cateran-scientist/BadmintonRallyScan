# -*- coding: utf-8 -*-
"""在已缓存的信号上做参数搜索（复刻 rally_stream 的判据）"""
import csv
import itertools
import pickle

import numpy as np

SIG = r'P:\tracknet\sig\stream_signals.pkl'
CSV = r'P:\tracknet\sig\manual.csv'
FPS = 10.0


def load():
    d = pickle.load(open(SIG, 'rb'))
    rises = d['rises']
    raw = d['raw']
    t0, t1 = d['t0'], d['t1']
    mot = []
    for i in range(len(raw)):
        lo = max(0, i - 4)
        mot.append(raw[lo:i + 1].sum() / (i + 1 - lo))
    mt = t0 + np.arange(len(mot)) / FPS
    return dict(t0=t0, t1=t1, rises=rises, mt=mt, ma=np.array(mot))


def manual():
    return [(float(r['start_s']), float(r['end_s'])) for r in
            csv.DictReader(open(CSV, encoding='utf-8-sig'))]


def motion_mean(S, a, b):
    i0 = int(np.searchsorted(S['mt'], a))
    i1 = int(np.searchsorted(S['mt'], b, side='right'))
    if i1 <= i0:
        return 0.0
    return float(S['ma'][i0:i1].mean())


def hits_of(S):
    arr = S['rises']
    t, rise = arr[:, 0], arr[:, 1]
    edges = np.arange(0, len(rise), 200)
    local = np.array([np.percentile(rise[max(k - 180, 0):k + 200], 90) for k in edges])
    if len(edges) == 1:
        thr = np.array([max(7.0, 3.1 * local[0])])
    else:
        thr = np.maximum(7.0, 3.1 * np.interp(np.arange(len(rise)), edges, local))
    strength = rise / thr
    out = []
    for k in np.flatnonzero(strength >= 1.0):
        if out and t[k] - out[-1][0] < 0.21:
            if strength[k] > out[-1][1]:
                out[-1] = (float(t[k]), float(strength[k]))
        else:
            out.append((float(t[k]), float(strength[k])))
    return out


def segment(S, hits, P):
    valid = [(t, s) for t, s in hits
             if motion_mean(S, t - 0.8, t + 0.8) >= P['hit_gate']]
    chains, cur = [], []
    for h in valid:
        if cur and h[0] - cur[-1][0] > P['chain_gap']:
            chains.append(cur); cur = []
        cur.append(h)
    if cur:
        chains.append(cur)
    segs = []
    for c in chains:
        pieces, piece = [], [c[0]]
        for h in c[1:]:
            if h[0] - piece[-1][0] > P['split_gap'] and \
                    motion_mean(S, piece[-1][0] + 0.3, h[0] - 0.3) < P['split_motion']:
                pieces.append(piece); piece = [h]
            else:
                piece.append(h)
        pieces.append(piece)
        for p in pieces:
            if len(p) < P['min_hits'] or p[-1][0] - p[0][0] < P['min_span']:
                continue
            mot = motion_mean(S, p[0][0], p[-1][0])
            if mot < P['seg_motion']:
                continue
            segs.append(dict(start=round(max(S['t0'], p[0][0] - P['pre']), 2),
                             end=round(min(S['t1'], p[-1][0] + P['post']), 2),
                             hits=len(p), motion=round(mot, 4)))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] <= out[-1]['end']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
        else:
            out.append(s)
    return out


def ov(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def evaluate(M, segs, detail=False):
    hits, dse, dee = 0, [], []
    for s, e in M:
        dur = e - s
        ovs = [ov(s, e, g['start'], g['end']) for g in segs]
        best = max(ovs, default=0)
        ok = best >= max(0.6, 0.35 * dur)
        if ok:
            hits += 1
            g = segs[int(max(range(len(segs)), key=lambda i: ovs[i]))]
            dse.append(g['start'] - s); dee.append(g['end'] - e)
        elif detail:
            print('   MISS %6.2f-%6.2f (%4.1fs) best=%.2f' % (s, e, dur, best))
    used = set()
    for s, e in M:
        dur = e - s
        ovs = [ov(s, e, g['start'], g['end']) for g in segs]
        if max(ovs, default=0) >= max(0.6, 0.35 * dur) or sum(ovs) / dur >= 0.6:
            used.add(int(max(range(len(segs)), key=lambda i: ovs[i])))
    fp = [i for i in range(len(segs)) if i not in used]
    fp_dur = sum(segs[i]['end'] - segs[i]['start'] for i in fp)
    pred = sum(g['end'] - g['start'] for g in segs)
    covered = sum(sum(ov(g['start'], g['end'], s, e) for s, e in M) for g in segs)
    prec = covered / max(1e-6, pred)
    rec = hits / len(M)
    return dict(rec=rec, hits=hits, n=len(M), nseg=len(segs), fp=len(fp), fp_dur=fp_dur,
                prec=prec, ds=np.mean(np.abs(dse)) if dse else 9, de=np.mean(np.abs(dee)) if dee else 9)


if __name__ == '__main__':
    S = load()
    M = manual()
    hits = hits_of(S)
    print('击球点 %d 个' % len(hits))
    base = dict(hit_gate=0.034, chain_gap=4.2, split_gap=2.0, split_motion=0.034,
                min_hits=4, min_span=2.0, seg_motion=0.040, pre=0.4, post=1.0)
    e = evaluate(M, segment(S, hits, base))
    print('基准', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()})

    grid = dict(
        min_hits=[2, 3, 4],
        min_span=[0.8, 1.2, 1.6, 2.0],
        seg_motion=[0.030, 0.035, 0.040],
        hit_gate=[0.030, 0.034, 0.038],
        chain_gap=[3.4, 4.2, 5.2],
        split_gap=[2.0, 2.6],
        pre=[0.4], post=[1.0],
    )
    keys = list(grid)
    rows = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        P = dict(base); P.update(dict(zip(keys, vals)))
        sg = segment(S, hits, P)
        e = evaluate(M, sg)
        # 分数：检测率为主，精度和边界次之
        score = 100 * e['rec'] + 22 * e['prec'] - 0.45 * e['fp_dur'] \
                - 1.6 * (e['ds'] - 1.0 if e['ds'] < 6 else 6) - 1.0 * (e['de'] - 1.2 if e['de'] < 6 else 6)
        rows.append((score, P, e))
    rows.sort(key=lambda r: -r[0])
    print('\n前 15：')
    for sc, P, e in rows[:15]:
        print(' %.1f rec=%d/%d prec=%.2f fp=%d/%.0fs nseg=%d ds=%.2f de=%.2f | mh=%d ms=%.1f sm=%.3f hg=%.3f cg=%.1f sg=%.1f' % (
            sc, e['hits'], e['n'], e['prec'], e['fp'], e['fp_dur'], e['nseg'], e['ds'], e['de'],
            P['min_hits'], P['min_span'], P['seg_motion'], P['hit_gate'], P['chain_gap'], P['split_gap']))
