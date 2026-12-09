# -*- coding: utf-8 -*-
"""「去臂」的 0.00% 是不是运气？—— 按段自助法（2026-12-10 02:5x）

上一轮的教训（§30B.5）：0.0% 可能是子集偏差。所以这里对「去臂去头 20 段」做按段重抽，
看 EER 的分布，并顺带把原先漏判的两对在新口径下的距离点名。
"""
from itertools import combinations

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5
RNG = np.random.default_rng(20261210)

z = np.load(P.cache(VAR, 'chroma_lab3'), allow_pickle=True)
META, NA, MA3, CN = z['meta'], z['na'], z['ma3'], z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES)
HN, _LB = P.load_idlab(VAR)
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < MIN_SEG:
        continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
D3 = NS * 3


def wmed(VV, W, ok):
    out = np.full(VV.shape[1], np.nan, np.float32)
    for j in range(VV.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = VV[s, j]; w = W[s, j]
        o = np.argsort(v); v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


FP = np.full((len(segs), D3), np.nan, np.float32)
VAL = np.zeros((len(segs), D3), bool)
for sx in segs:
    ks = sx['ks']
    VV = MA3[ks].reshape(len(ks), D3).astype(np.float32)
    NN = NA[ks]
    Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
    ok = (NN >= 1).repeat(3, 1) & (Wc > 0)
    FP[sx['sid']] = wmed(np.where(ok, VV, 0.0), Wc, ok)
    VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])

ARM = lambda nm: nm.startswith('uarm') or nm.startswith('farm')
HEAD = lambda nm: nm.startswith('head')
K20 = [3 * j + c for j in range(NS) if not ARM(NAMES[j]) and not HEAD(NAMES[j]) for c in (0, 1, 2)]
K34 = list(range(D3))
ALL_INTRA = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
ALL_INTER = [(a, b) for a, b in combinations(segs, 2)
             if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def dist_cv(F, V, ix, a, b):
    kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
    s = np.zeros(len(ix)); c = np.zeros(len(ix))
    for (u, v_) in ALL_INTRA:
        if fold[u['sid']] in kk or fold[v_['sid']] in kk:
            continue
        m = V[u['sid']][ix] & V[v_['sid']][ix]
        d = F[u['sid']][ix] - F[v_['sid']][ix]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2))
    s2 = np.where(np.isfinite(s2), s2, mu)
    w = 1.0 / (s2 + 0.1 * mu + 0.0025)
    m = V[a['sid']][ix] & V[b['sid']][ix]
    return float(np.sqrt((((F[a['sid']][ix][m] - F[b['sid']][ix][m]) ** 2) * w[m]).sum() * (len(ix) / m.sum())))


def eer(F, V, ix, intra, inter):
    A = []; B = []
    sig = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in sig:
            s = np.zeros(len(ix)); c = np.zeros(len(ix))
            for (u, v_) in intra:
                if fold[u['sid']] in kk or fold[v_['sid']] in kk:
                    continue
                m = VAL[u['sid']][ix] & VAL[v_['sid']][ix]
                d = F[u['sid']][ix] - F[v_['sid']][ix]
                s[m] += d[m] ** 2
                c[m] += 1
            s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
            mu = float(np.nanmean(s2))
            s2 = np.where(np.isfinite(s2), s2, mu)
            sig[kk] = 1.0 / (s2 + 0.1 * mu + 0.0025)
        w = sig[kk]
        u, v_ = F[a['sid']][ix], F[b['sid']][ix]
        m = VAL[a['sid']][ix] & VAL[b['sid']][ix]
        k = int(m.sum())
        d = float(np.sqrt((((u[m] - v_[m]) ** 2) * w[m]).sum() * (len(ix) / k))) if k >= 8 else np.nan
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    best = 9.0
    for th in np.linspace(2, 60, 580):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best:
            best = e
    return best


print('原口径：')
for tag, ix in (('G34', K34), ('去臂去头20', K20)):
    print('  %-10s EER %.2f%%' % (tag, 100 * eer(FP, VAL, ix, ALL_INTRA, ALL_INTER)))

# 原 G34 漏判的每一对，在新口径下的距离
print()
print('原来 G34 漏判的同人对，在「去臂去头 20 段」口径下：')
nm = lambda sx: '#%d %s %d-%d' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
for (a, b) in ALL_INTRA:
    d34 = dist_cv(FP, VAL, K34, a, b)
    if not np.isfinite(d34) or d34 <= 18.20:
        continue
    d20 = dist_cv(FP, VAL, K20, a, b)
    print('  %s  vs  %s    G34 %.2f  →  20段 %.2f' % (nm(a), nm(b), d34, d20))

NSEG = len(segs)
print()
print('按段自助法（%d 次重抽，每次 47 段有放回）：' % 500)
res = {}
for tag, ix in (('G34', K34), ('去臂去头20', K20)):
    vals = []
    for _ in range(500):
        pick = RNG.integers(0, NSEG, NSEG)
        inst = [segs[i] for i in pick]
        intra = [(inst[i], inst[j]) for i in range(NSEG) for j in range(i + 1, NSEG)
                 if inst[i]['who'] == inst[j]['who'] and inst[i]['sid'] != inst[j]['sid']]
        inter = [(inst[i], inst[j]) for i in range(NSEG) for j in range(i + 1, NSEG)
                 if inst[i]['who'] != inst[j]['who']
                 and min(inst[i]['f1'], inst[j]['f1']) - max(inst[i]['f0'], inst[j]['f0']) + 1 >= 5]
        if len(intra) < 20 or len(inter) < 20:
            continue
        vals.append(eer(FP, VAL, ix, intra, inter))
    vals = np.array(vals) * 100
    res[tag] = vals
    print('  %-10s n=%d  EER 中位 %.2f%%  90%% 区间 [%.2f, %.2f]  零错误比例 %.0f%%'
          % (tag, len(vals), np.median(vals), np.percentile(vals, 5), np.percentile(vals, 95),
             100.0 * (vals <= 1e-9).mean()))
