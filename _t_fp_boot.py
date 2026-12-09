# -*- coding: utf-8 -*-
"""细分 28 段的 0.00% 稳不稳？—— 按段自助法（2026-12-10 03:1x）

与 `_t_lab3_parts_boot.py` 同一套重抽逻辑，只把指纹换成 `parse_fp` 里的 28 段几何细分。
对比：G34（现行） / G20（去臂去头） / G28（躯干 8 + 大腿 4 + 小腿 4 + 脚 2）。
"""
from itertools import combinations

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5
RNG = np.random.default_rng(20261210)

z0 = np.load(P.cache(VAR, 'chroma_lab3'), allow_pickle=True)
META, NA, MA3, CN = z0['meta'], z0['na'], z0['ma3'], z0['cn']
N0 = [str(x) for x in z0['names']]
z1 = np.load(P.cache(VAR, 'parse_fp'), allow_pickle=True)
G, GN = z1['g'], z1['gn']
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


def build(fv, fn, min_px, use_conf):
    nseg = fv.shape[1]; D = nseg * 3
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        VV = fv[ks].reshape(len(ks), D).astype(np.float32)
        NN = fn[ks]
        Wc = (np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
              if use_conf else np.ones((len(ks), D), np.float32))
        ok = (NN >= min_px).repeat(3, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, VV, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


F34, V34 = build(MA3, NA, 1, True)
F28, V28 = build(G, GN, 8, False)
ARM = lambda nm: nm.startswith('uarm') or nm.startswith('farm')
HEAD = lambda nm: nm.startswith('head')
K34 = list(range(F34.shape[1]))
K20 = [3 * j + c for j in range(len(N0)) if not ARM(N0[j]) and not HEAD(N0[j]) for c in (0, 1, 2)]
K28 = list(range(F28.shape[1]))

INTRA = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
INTER = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def eer(F, V, ix, intra, inter):
    A = []; B = []; sig = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in sig:
            s = np.zeros(len(ix)); c = np.zeros(len(ix))
            for (u, v_) in intra:
                if fold[u['sid']] in kk or fold[v_['sid']] in kk or u['sid'] == v_['sid']:
                    continue
                m = V[u['sid']][ix] & V[v_['sid']][ix]
                d = F[u['sid']][ix] - F[v_['sid']][ix]
                s[m] += d[m] ** 2
                c[m] += 1
            s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
            mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
            s2 = np.where(np.isfinite(s2), s2, mu)
            sig[kk] = 1.0 / (s2 + 0.1 * mu + 0.0025)
        w = sig[kk]
        u, v_ = F[a['sid']][ix], F[b['sid']][ix]
        m = V[a['sid']][ix] & V[b['sid']][ix]
        k = int(m.sum())
        d = float(np.sqrt((((u[m] - v_[m]) ** 2) * w[m]).sum() * (len(ix) / k))) if k >= max(2, min(8, len(ix))) else np.nan
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    if len(Af) < 5 or len(Bf) < 5:
        return np.nan
    best = 9.0
    for th in np.linspace(2, 60, 580):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best:
            best = e
    return best


print('点估计：')
SCH = (('G34', F34, V34, K34), ('G20', F34, V34, K20), ('G28', F28, V28, K28))
for tag, F, V, ix in SCH:
    print('  %-5s EER %.2f%%' % (tag, 100 * eer(F, V, ix, INTRA, INTER)))

NSEG = len(segs)
print()
print('按段自助法（400 次重抽）：')
for tag, F, V, ix in SCH:
    vals = []
    for _ in range(400):
        pick = RNG.integers(0, NSEG, NSEG)
        inst = [segs[i] for i in pick]
        intra = [(inst[i], inst[j]) for i in range(NSEG) for j in range(i + 1, NSEG)
                 if inst[i]['who'] == inst[j]['who'] and inst[i]['sid'] != inst[j]['sid']]
        inter = [(inst[i], inst[j]) for i in range(NSEG) for j in range(i + 1, NSEG)
                 if inst[i]['who'] != inst[j]['who']
                 and min(inst[i]['f1'], inst[j]['f1']) - max(inst[i]['f0'], inst[j]['f0']) + 1 >= 5]
        if len(intra) < 20 or len(inter) < 15:
            continue
        vals.append(eer(F, V, ix, intra, inter))
    vals = np.array([v for v in vals if np.isfinite(v)]) * 100
    print('  %-5s n=%3d  EER 中位 %.2f%%  90%% 区间 [%.2f, %.2f]  零错误 %.0f%%'
          % (tag, len(vals), np.median(vals), np.percentile(vals, 5), np.percentile(vals, 95),
             100.0 * (vals <= 0.25).mean()))
