# -*- coding: utf-8 -*-
"""L 原文（M0 + L,a,b，34 段）口径下的两个极端对：同人最远 24.02 / 异人最近 19.13。

口径与 `_t_chroma_lab3_eval.py` 的 `M0-lab-102` 完全相同（严格交叉验证：σ 只用两折都不涉及的同人对）。
本脚本只负责把这两对**点名**，并拆出「哪个段贡献了多少距离」，供出图脚本使用。
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import _t_paths as P

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5

z = np.load(P.cache(VAR, 'chroma_lab3'), allow_pickle=True)
META, NA, MA3, CN = z['meta'], z['na'], z['ma3'], z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D3 = NS * 3
HN, _ = P.load_idlab(VAR)
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    if len(ks) < MIN_SEG:
        continue
    ks = np.array(sorted(ks))
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])

intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def wmed(V, W, ok):
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v); v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


FP = np.full((len(segs), D3), np.nan, np.float32)
VAL = np.zeros((len(segs), D3), bool)
for sx in segs:
    ks = sx['ks']
    V = MA3[ks].reshape(len(ks), D3).astype(np.float32)
    N = NA[ks]
    Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
    ok = (N >= 1).repeat(3, 1) & (Wc > 0)
    FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
    VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])

DIM_ACT = D3


def sigma_w(skip):
    s = np.zeros(D3); c = np.zeros(D3)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL[a['sid']] & VAL[b['sid']]
        d = FP[a['sid']] - FP[b['sid']]
        s[m] += d[m] ** 2; c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def dist(a, b):
    kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
    w = sigma_w(set(kk))
    u, v = FP[a['sid']], FP[b['sid']]
    m = VAL[a['sid']] & VAL[b['sid']] & np.isfinite(u) & np.isfinite(v)
    k = int(m.sum())
    if k < 8:
        return np.nan, None, None
    contrib = np.zeros(D3)
    contrib[m] = ((u[m] - v[m]) ** 2) * w[m] * (DIM_ACT / k)
    return float(np.sqrt(contrib.sum())), contrib, (u, v, m, w)


A = []; B = []
for (a, b) in intra:
    A.append(dist(a, b)[0])
for (a, b) in inter:
    B.append(dist(a, b)[0])
A = np.array(A); B = np.array(B)
print('同人 %d 对（有限 %d）：max %.4f' % (len(A), np.isfinite(A).sum(), np.nanmax(A)))
print('异人 %d 对（有限 %d）：min %.4f' % (len(B), np.isfinite(B).sum(), np.nanmin(B)))
print()

nm = lambda sx: '#%d %-6s %s-%s %3d帧' % (sx['tid'], HN[sx['who']], '%d:%05.2f' % (sx['f0'] / 25.0, (sx['f0'] % 25) / 25.0),
                                          '%d:%05.2f' % (sx['f1'] / 25.0, (sx['f1'] % 25) / 25.0), len(sx['ks']))


def report(tag, pairs, dvals, pick):
    idx = pick(dvals)
    a, b = pairs[idx]
    d, contrib, extra = dist(a, b)
    print('=== %s ===' % tag)
    print('  %s' % nm(a))
    print('  %s' % nm(b))
    print('  距离 %.3f（口径 M0 + L,a,b，严格交叉验证）' % d)
    if contrib is None:
        return
    per = contrib.reshape(NS, 3).sum(1)
    order = np.argsort(-per)
    print('  按段拆（白化单位，平方和 = d²）：')
    u, v, m, w = extra
    for j in order[:10]:
        i0 = 3 * j
        dl = (v[i0] - u[i0]) if m[i0] else np.nan
        da = (v[i0 + 1] - u[i0 + 1]) if m[i0 + 1] else np.nan
        db = (v[i0 + 2] - u[i0 + 2]) if m[i0 + 2] else np.nan
        print('    %-9s %7.2f   ΔL %+7.1f  Δa %+6.1f  Δb %+6.1f' % (NAMES[j], per[j], dl, da, db))
    print('  合计 %.2f = d² %.2f  ⇒ d %.2f' % (per.sum(), per.sum(), np.sqrt(per.sum())))
    print()


fin_intra = [(p, A[i]) for i, p in enumerate(intra) if np.isfinite(A[i])]
fin_inter = [(p, B[i]) for i, p in enumerate(inter) if np.isfinite(B[i])]
pairA, dA = max(fin_intra, key=lambda t: t[1])
pairB, dB = min(fin_inter, key=lambda t: t[1])

report('同人最远', [pairA], np.array([dA]), lambda v: 0)
report('异人最近', [pairB], np.array([dB]), lambda v: 0)

json.dump({'intra': [[int(pairA[0]['tid']), int(pairA[0]['f0']), int(pairA[1]['tid']), int(pairA[1]['f0'])], dA],
           'inter': [[int(pairB[0]['tid']), int(pairB[0]['f0']), int(pairB[1]['tid']), int(pairB[1]['f0'])], dB]},
          open(P.out('_extreme_pairs.json'), 'w'), ensure_ascii=False, indent=1)
