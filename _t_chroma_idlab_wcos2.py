# -*- coding: utf-8 -*-
"""严格版交叉验证：每对只评一次，σ 不碰这对涉及的任何一折。

原 _t_chroma_idlab_len/_wcos 的 5 折只评「两段同折」的对（跨折的对一次都没评），
本脚本改成：每对归到 max(折a, 折b) 那一轮，σ 只用「两折都不涉及」的同人对估。
于是 251 同人对 + 114 异人同场对 全部各评一次，且 σ 没见过它们的任何一段。
"""
import math
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META, MEAN, CONF = z['meta'], z['mean'], z['conf']
NS, D = 34, 68
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0); Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


def build(MIN):
    segs = []
    for (t, s), ks in key.items():
        ks = np.array(sorted(ks))
        if len(ks) < MIN:
            continue
        segs.append(dict(tid=t, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
    segs.sort(key=lambda x: (x['who'], x['f0']))
    for i, sx in enumerate(segs):
        sx['sid'] = i
    FP = np.zeros((len(segs), D), np.float32)
    for sx in segs:
        ks = sx['ks']
        V = MEAN[ks].reshape(len(ks), D)
        Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
        Vf = np.where(Wc > 0, V, np.nan)
        cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
        FP[sx['sid']] = wmedian_cols(np.where(Wc > 0, V, cm), Wc)
    return segs, FP


def cosang(u, v):
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-9 or nv < 1e-9:
        return np.nan
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv)))))


def wcosang(u, v, w):
    su = float((u * u * w).sum()); sv = float((v * v * w).sum())
    if su < 1e-12 or sv < 1e-12:
        return np.nan
    return math.degrees(math.acos(max(-1.0, min(1.0, float((u * v * w).sum()) / math.sqrt(su * sv)))))


def wdist(u, v, w):
    return float(np.sqrt((((u - v) ** 2) * w).sum()))


def eer(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    auc = float((B[:, None] > A[None, :]).mean() + 0.5 * (B[:, None] == A[None, :]).mean())
    vs = np.unique(np.concatenate([A, B]))
    ths = (vs[:-1] + vs[1:]) / 2
    if len(ths) > 800:
        ths = ths[np.linspace(0, len(ths) - 1, 800).astype(int)]
    err = np.array([(A > t).mean() + (B <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return auc, 100 * float(err[k]), float(ths[k]), float(A.max()), float(np.percentile(A, 95)), float(B.min())


for MIN in (12, 20, 30):
    segs, FP = build(MIN)
    intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
    inter = [(a, b) for a, b in combinations(segs, 2)
             if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
    NF = 5
    fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
    cache = {}

    def sigma_for(kk):
        if kk in cache:
            return cache[kk]
        tr = [FP[a['sid']] - FP[b['sid']] for (a, b) in intra
              if fold[a['sid']] not in kk and fold[b['sid']] not in kk]
        S = np.stack(tr); sig2 = (S ** 2).mean(0); lam = sig2.mean()
        cache[kk] = 1.0 / (sig2 + 0.1 * lam + 0.0025)
        return cache[kk]

    out = {k: ([], []) for k in ('A', 'B', 'C')}
    ntest = 0
    for (a, b) in intra + inter:
        fa, fb = int(fold[a['sid']]), int(fold[b['sid']])
        kk = frozenset((fa, fb))
        w = sigma_for(kk)
        u, v = FP[a['sid']], FP[b['sid']]
        which = 0 if a['who'] == b['who'] else 1
        out['A'][which].append(cosang(u, v))
        out['B'][which].append(wcosang(u, v, w))
        out['C'][which].append(wdist(u, v, w))
        ntest += 1
    print('\n=== MIN=%d：段 %d，同人对 %d，异人同场对 %d，实际评分 %d 对（每对一次）==='
          % (MIN, len(segs), len(intra), len(inter), ntest))
    for kk, nm in (('A', '原始夹角'), ('B', '白化后夹角'), ('C', '白化欧氏')):
        auc, e, th, amax, a95, bmin = eer(out[kk][0], out[kk][1])
        print('  %-10s AUC %.3f  EER %4.1f%%  阈 %6.2f | 同人 最大 %6.2f p95 %6.2f | 异人 最小 %6.2f  裕度 %+6.2f'
              % (nm, auc, e, th, amax, a95, bmin, bmin - amax))
