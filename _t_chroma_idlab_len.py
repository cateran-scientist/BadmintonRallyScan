# -*- coding: utf-8 -*-
"""段最短帧数对区分度的影响（决定「多长的段才配单独定身份」）"""
import json, math
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; MEAN = z['mean']; CONF = z['conf']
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


def run(MIN):
    segs = []
    for (t, s), ks in key.items():
        ks = np.array(sorted(ks))
        if len(ks) < MIN: continue
        segs.append(dict(tid=t, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
    segs.sort(key=lambda x: (x['who'], x['f0']))
    for i, sx in enumerate(segs): sx['sid'] = i
    FP = np.zeros((len(segs), D), np.float32)
    for sx in segs:
        ks = sx['ks']
        V = MEAN[ks].reshape(len(ks), D)
        Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
        Vf = np.where(Wc > 0, V, np.nan)
        cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
        FP[sx['sid']] = wmedian_cols(np.where(Wc > 0, V, cm), Wc)
    intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
    inter = [(a, b) for a, b in combinations(segs, 2)
             if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
    if len(intra) < 5 or len(inter) < 5:
        print('MIN=%d 样本不足' % MIN); return
    NF = 5
    fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
    allA, allB = [], []
    for k in range(NF):
        tr = [FP[a['sid']] - FP[b['sid']] for (a, b) in intra if fold[a['sid']] != k and fold[b['sid']] != k]
        if len(tr) < 5: continue
        S = np.stack(tr); sig2 = (S ** 2).mean(0)
        w = 1.0 / (sig2 + 0.1 * sig2.mean() + 0.0025)
        d = lambda a, b: float(np.sqrt((((FP[a['sid']] - FP[b['sid']]) ** 2) * w).sum()))
        allA += [d(a, b) for (a, b) in intra if fold[a['sid']] == k and fold[b['sid']] == k]
        allB += [d(a, b) for (a, b) in inter if fold[a['sid']] == k and fold[b['sid']] == k]
    A = np.array(allA); B = np.array(allB)
    auc = float((B[:, None] > A[None, :]).mean())
    best = (9, 0)
    for th in np.linspace(A.min() * .5, B.max(), 400):
        e = ((A > th).mean() + (B <= th).mean()) / 2
        if e < best[0]: best = (e, th)
    # 同时报夹角口径
    nu = np.linalg.norm(FP, axis=1)
    Ac, Bc = [], []
    for (a, b) in intra:
        Ac.append(math.degrees(math.acos(max(-1, min(1, float(FP[a['sid']] @ FP[b['sid']]) / (nu[a['sid']] * nu[b['sid']]))))))
    for (a, b) in inter:
        Bc.append(math.degrees(math.acos(max(-1, min(1, float(FP[a['sid']] @ FP[b['sid']]) / (nu[a['sid']] * nu[b['sid']]))))))
    Ac = np.array(Ac); Bc = np.array(Bc)
    bc = (9, 0)
    for th in np.arange(20, 80, .5):
        e = ((Ac > th).mean() + (Bc <= th).mean()) / 2
        if e < bc[0]: bc = (e, th)
    print('MIN=%-3d 段%2d 同人%3d 异人%3d | 白化 AUC %.3f EER %4.1f%% (阈%.2f 同人p95 %.2f 最大 %.2f 异人最小 %.2f)'
          ' | 夹角 AUC %.3f EER %4.1f%%'
          % (MIN, len(segs), len(intra), len(inter), auc, 100 * best[0], best[1],
             np.percentile(A, 95), A.max(), B.min(),
             float((Bc[:, None] > Ac[None, :]).mean()), 100 * bc[0]))


for m in (12, 20, 30, 45, 60):
    run(m)
