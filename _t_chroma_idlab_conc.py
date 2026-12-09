# -*- coding: utf-8 -*-
"""用户提议：68 维（34 段 × (a,b)）再加 34 维「浓度」= 每段的模长 |(a,b)|，共 102 维，
   然后在 102 维里算白化夹角，看能不能救回夹角丢掉的浓度信息。

一次性对照（严格交叉验证，每对只评一次，σ 不碰这对涉及的任何一折）：
  A 原始夹角 68            （参考，旧口径）
  B 白化夹角 68            （已被废弃）
  C 白化欧氏 68            （§30B.6 定稿口径）
  D 白化夹角 102（r = |(a,b)|）
  D2 白化夹角 102（r = log(1+|(a,b)|)）
  E 白化欧氏 102           （同一个 102 维向量，只改最后一步）
  F 白化夹角 102，但浓度维的权重乘 k（k=0.25/1/4），看有没有可调的余量

注意：夹角对 102 维向量整体归一化 ⇒ 对「全局整体变亮/变暗」免疫（这是它的优点），
      同时保留各段之间的浓度比例（这是补回来的信息）。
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


def conc(FP, mode):
    """34 维浓度：每段的模长（可先 log 压缩）"""
    P = FP.reshape(len(FP), NS, 2)
    r = np.hypot(P[:, :, 0], P[:, :, 1])
    if mode == 'log':
        r = np.log1p(r)
    return r.astype(np.float32)


NAMES = {}


def run(MIN):
    segs, FP = build(MIN)
    intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
    inter = [(a, b) for a, b in combinations(segs, 2)
             if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
    NF = 5
    fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
    r_raw = conc(FP, 'raw'); r_log = conc(FP, 'log')
    FP102 = np.concatenate([FP, r_raw], 1)
    FP102L = np.concatenate([FP, r_log], 1)

    cache = {}

    def sigma_for(kk, X):
        key2 = (kk, id(X))
        if key2 in cache:
            return cache[key2]
        tr = [X[a['sid']] - X[b['sid']] for (a, b) in intra
              if fold[a['sid']] not in kk and fold[b['sid']] not in kk]
        S = np.stack(tr); sig2 = (S ** 2).mean(0); lam = sig2.mean()
        cache[key2] = 1.0 / (sig2 + 0.1 * lam + 0.0025)
        return cache[key2]

    out = {k: ([], []) for k in ('A', 'B', 'C', 'D', 'D2', 'E', 'F025', 'F4', 'G', 'H')}
    for (a, b) in intra + inter:
        fa, fb = int(fold[a['sid']]), int(fold[b['sid']])
        kk = frozenset((fa, fb))
        u, v = FP[a['sid']], FP[b['sid']]
        u2, v2 = FP102[a['sid']], FP102[b['sid']]
        u3, v3 = FP102L[a['sid']], FP102L[b['sid']]
        w68 = sigma_for(kk, FP); w102 = sigma_for(kk, FP102); w102L = sigma_for(kk, FP102L)
        which = 0 if a['who'] == b['who'] else 1
        out['A'][which].append(cosang(u, v))
        out['B'][which].append(wcosang(u, v, w68))
        out['C'][which].append(wdist(u, v, w68))
        out['D'][which].append(wcosang(u2, v2, w102))
        out['D2'][which].append(wcosang(u3, v3, w102L))
        out['E'][which].append(wdist(u2, v2, w102))
        # 只压/抬浓度那 34 维的权重
        for tag, k in (('F025', 0.25), ('F4', 4.0)):
            w = w102.copy(); w[D:] *= k
            out[tag][which].append(wcosang(u2, v2, w))
        # G/H：只用 34 维浓度自己（看浓度本身有多少身份信息）
        w34 = sigma_for(kk, r_raw)
        out['G'][which].append(wdist(r_raw[a['sid']], r_raw[b['sid']], w34))
        out['H'][which].append(wcosang(r_raw[a['sid']], r_raw[b['sid']], w34))

    print('\n=== MIN=%d：段 %d，同人对 %d，异人同场对 %d ===' % (MIN, len(segs), len(intra), len(inter)))
    print('  %-26s %-6s %-7s %-7s %s' % ('口径', 'AUC', 'EER', '阈值', '同人最大/p95 | 异人最小 | 裕度'))
    for kk, nm in (('A', 'A 原始夹角 68'), ('B', 'B 白化夹角 68'), ('C', 'C 白化欧氏 68 ★定稿'),
                   ('D', 'D 白化夹角 102(模长)'), ('D2', 'D2 白化夹角 102(log模长)'),
                   ('E', 'E 白化欧氏 102'), ('F025', 'F 102，浓度权×0.25'), ('F4', 'F 102，浓度权×4'),
                   ('G', 'G 只用 34 维浓度·欧氏'), ('H', 'H 只用 34 维浓度·夹角')):
        auc, e, th, amax, a95, bmin = eer(out[kk][0], out[kk][1])
        print('  %-26s %.3f  %5.1f%%  %7.2f  %6.2f/%5.2f | %6.2f | %+6.2f'
              % (nm, auc, e, th, amax, a95, bmin, bmin - amax))
    return segs, FP, r_raw


for MIN in (12, 20, 30):
    run(MIN)
