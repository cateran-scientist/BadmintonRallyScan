# -*- coding: utf-8 -*-
"""精确取出点名的几段，逐口径报分数/阈值/余量/同类排名。
修上一个脚本的 bug：tid 在一条轨迹内有多段（segi），必须按 (tid, f0) 精确定位。
另补 MIN=30 的留一人法，看长段上 C 与 D2 到底谁稳。
"""
import json
from itertools import combinations

import numpy as np

src = open('P:/tracknet/_t_chroma_idlab_conc.py', encoding='utf-8').read()
exec(src.split('for MIN in (12, 20, 30):')[0])           # noqa: S102

try:
    _L = json.load(open('P:/tracknet/labels/identity_labels_ylp640_256.json', encoding='utf-8'))['data']
    NAMES = list(_L.get('names') or [])
except Exception:
    NAMES = []


def nm(w):
    return NAMES[w] if 0 <= w < len(NAMES) else '#%d' % w


def prep(MIN):
    segs, FP = build(MIN)
    NF = 5
    fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
    r_raw, r_log = conc(FP, 'raw'), conc(FP, 'log')
    X = {'68': FP, '102': np.concatenate([FP, r_raw], 1), '102L': np.concatenate([FP, r_log], 1)}
    intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
    inter = [(a, b) for a, b in combinations(segs, 2)
             if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]

    def fit(Xm, exf=frozenset(), exw=None):
        tr = [Xm[a['sid']] - Xm[b['sid']] for (a, b) in intra
              if int(fold[a['sid']]) not in exf and int(fold[b['sid']]) not in exf
              and not (exw is not None and (a['who'] == exw or b['who'] == exw))]
        if len(tr) < 10:
            return None
        S = np.stack(tr); s2 = (S ** 2).mean(0); lam = float(s2.mean())
        return 1.0 / (s2 + 0.1 * lam + 0.0025)

    def val(a, b, k):
        i, j = a['sid'], b['sid']
        kk = frozenset((int(fold[i]), int(fold[j])))
        if k == 'B':
            return wcosang(X['68'][i], X['68'][j], fit(X['68'], kk))
        if k == 'C':
            return wdist(X['68'][i], X['68'][j], fit(X['68'], kk))
        if k == 'D2':
            return wcosang(X['102L'][i], X['102L'][j], fit(X['102L'], kk))
        raise KeyError(k)

    rows = []
    for (a, b) in intra + inter:
        rows.append(dict(same=(a['who'] == b['who']), a=a, b=b,
                         B=val(a, b, 'B'), C=val(a, b, 'C'), D2=val(a, b, 'D2')))
    th = {}
    for k in ('B', 'C', 'D2'):
        P = np.array([r[k] for r in rows if r['same']], float)
        N = np.array([r[k] for r in rows if not r['same']], float)
        T = eer(P, N)
        th[k] = dict(t=T[2], e=T[1], P=P, N=N)
    return segs, rows, th, intra, X, fit


def find(segs, tid, f0):
    for s in segs:
        if s['tid'] == tid and s['f0'] == f0:
            return s
    return None


for MIN in (12, 20):
    segs, rows, th, intra, X, fit = prep(MIN)
    print('\n' + '=' * 96)
    print('MIN=%d  段 %d  同人对 %d  异人对 %d' % (MIN, len(segs),
          sum(1 for r in rows if r['same']), sum(1 for r in rows if not r['same'])))
    for k in ('B', 'C', 'D2'):
        print('   %-3s 阈 %6.2f  EER %5.2f%%' % (k, th[k]['t'], th[k]['e']))
    print('=' * 96)

    for (t1, f1_, t2, f2_) in ((28, 2997, 43, 5084), (1, 0, 3, 0), (1, 0, 3, 352)):
        A, B = find(segs, t1, f1_), find(segs, t2, f2_)
        if A is None or B is None:
            print('\n#%d@%d vs #%d@%d ：本口径（MIN=%d）里不存在（段 < %d 帧被剔）'
                  % (t1, f1_, t2, f2_, MIN, MIN))
            continue
        print('\n#%d[%d-%d, %d帧] %s   vs   #%d[%d-%d, %d帧] %s   → %s'
              % (A['tid'], A['f0'], A['f1'], len(A['ks']), nm(A['who']),
                 B['tid'], B['f0'], B['f1'], len(B['ks']), nm(B['who']),
                 '同人' if A['who'] == B['who'] else '异人'))
        r = next(x for x in rows if {x['a']['sid'], x['b']['sid']} == {A['sid'], B['sid']})
        for k in ('B', 'C', 'D2'):
            v = r[k]; t = th[k]['t']
            arr = th[k]['P'] if r['same'] else th[k]['N']
            if r['same']:
                rank = int((arr >= v).sum())
                print('    %-3s %7.2f   阈 %6.2f   余量 %+6.2f   %s   同类最差第 %d/%d'
                      % (k, v, t, t - v, '✓ 判同人' if v <= t else '✗ 判成不同人', rank, len(arr)))
            else:
                rank = int((arr <= v).sum())
                print('    %-3s %7.2f   阈 %6.2f   余量 %+6.2f   %s   同类最像第 %d/%d'
                      % (k, v, t, v - t, '✓ 判不同人' if v > t else '✗ 判成同人', rank, len(arr)))

# ---- MIN=30 的留一人法：长段上 C 与 D2 谁稳 ----
segs, rows, th, intra, X, fit = prep(30)
print('\n' + '=' * 96)
print('MIN=30 留一人法（σ 不碰该人任何一段）')
print('=' * 96)
for k in ('C', 'D2'):
    P, N = [], []
    for p in sorted(set(s['who'] for s in segs)):
        nseg = sum(1 for s in segs if s['who'] == p)
        if nseg < 2:
            continue
        w = fit(X['68' if k == 'C' else '102L'], frozenset(), p)
        if w is None:
            continue
        for r in rows:
            if p not in (r['a']['who'], r['b']['who']):
                continue
            if not r['same'] and min(r['a']['who'], r['b']['who']) != p:
                continue
            i, j = r['a']['sid'], r['b']['sid']
            v = (wdist(X['68'][i], X['68'][j], w) if k == 'C'
                 else wcosang(X['102L'][i], X['102L'][j], w))
            (P if r['same'] else N).append(v)
    auc, e, t, amax, a95, bmin = eer(P, N)
    print('  %-3s AUC %.3f  EER %5.2f%%  同人max %6.2f  异人min %6.2f  （同人 %d / 异人 %d）'
          % (k, auc, e, amax, bmin, len(P), len(N)))
