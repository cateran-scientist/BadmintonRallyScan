# -*- coding: utf-8 -*-
"""色度指纹优化 2 · 白化/马氏距离 + 分段交叉验证（人标真值，2026-12-09）

opt1 的结论：夹角 → **白化欧氏（σ 逐维，取自同人对）** 把 AUC 从 0.986 抬到 0.997、裕度由负转正。
本脚本把白化从「逐维」扩到「全协方差 + 收缩」，并换成**按段留出**的 5 折交叉验证（比单一
「后 0:50」那 13 对稳），同时保留夹角基线做同折对照。

距离：d² = Δᵀ Σ⁻¹ Δ，Σ = (1-α)·Σ_同人 + α·(tr/N)·I
  α=1 ⇒ 只除总方差（≈ 各向同性欧氏）
  Σ 只取对角 ⇒ 逐维白化（opt1 的最好口径）
  Σ 全协方差 ⇒ 马氏距离（能吃「整条向量一起漂」的照明偏移）
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META = z['meta']
MEAN, MED, M6, M14 = z['mean'], z['med'], z['m6'], z['m14']
CNT, CONF = z['cnt'], z['conf']
NAMES = [str(x) for x in z['names']]
NS = len(NAMES); D = NS * 2
EST = {'mean': MEAN, 'med': MED, 'm6': M6, 'm14': M14}
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = LB['names']
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < 12: continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs): sx['sid'] = i


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0); Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


def build_fp(est, cap=200):
    A = EST[est]; FP = np.zeros((len(segs), D), np.float32)
    for sx in segs:
        ks = sx['ks']
        if len(ks) > cap: ks = ks[np.linspace(0, len(ks) - 1, cap).astype(int)]
        V = A[ks].reshape(len(ks), D)
        Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
        Vf = np.where(Wc > 0, V, np.nan)
        cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
        FP[sx['sid']] = wmedian_cols(np.where(Wc > 0, V, cm), Wc)
    return FP


def phase_of(a, b):
    hi = max(a['f1'], b['f1']); lo = min(a['f0'], b['f0'])
    return 'tune' if hi < 3600 else ('val' if lo >= 3600 else 'mid')


intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter_co = [(a, b) for a, b in combinations(segs, 2)
            if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
print('段 %d 同人对 %d 异人同场对 %d' % (len(segs), len(intra), len(inter_co)))

# 5 折：按段分组（同一对人不会跨折泄漏）
NF = 5
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
print('折大小（段数）：', [int((fold == k).sum()) for k in range(NF)])


def auc_er(A, B):
    A = np.asarray(A); B = np.asarray(B)
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    if len(A) < 3 or len(B) < 3: return None
    auc = float((B[:, None] > A[None, :]).mean() + 0.5 * (B[:, None] == A[None, :]).mean())
    vs = np.unique(np.concatenate([A, B]))
    ths = (vs[:-1] + vs[1:]) / 2
    if len(ths) > 800: ths = ths[np.linspace(0, len(ths) - 1, 800).astype(int)]
    err = np.array([(A > t).mean() + (B < t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(nA=len(A), nB=len(B), auc=auc, eer=100 * float(err[k]), th=float(ths[k]),
                a50=float(np.median(A)), a95=float(np.percentile(A, 95)), amax=float(A.max()),
                bmin=float(B.min()), b05=float(np.percentile(B, 5)))


def dist_cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-6 or nv < 1e-6: return np.nan
    return math.degrees(math.acos(max(-1, min(1, float(u @ v) / (nu * nv)))))


def sampler(FP, mode, alpha):
    """返回 d(u,v) 函数。mode: 'cos' | 'euc' | 'diag' | 'full'"""
    if mode == 'cos': return dist_cos
    if mode == 'euc': return lambda u, v: float(np.linalg.norm(u - v))
    if mode == 'diag':
        return lambda u, v: float(np.sqrt((((u - v) ** 2) * Wdiag).sum()))

    def f(u, v):
        d = u - v
        return float(np.sqrt(max(0.0, d @ Minv @ d)))
    return f


def fit_sigma(FP, pairs, mode, alpha):
    ds = np.stack([FP[a['sid']] - FP[b['sid']] for a, b in pairs]) if pairs else np.zeros((1, D))
    S = np.cov(ds.T) if len(ds) > 2 else np.diag(np.ones(D))
    S = np.atleast_2d(S)
    mu = np.trace(S) / D
    if mode == 'diag':
        return np.diag(np.diag(S)) + np.eye(D) * 1e-3
    return (1 - alpha) * S + alpha * mu * np.eye(D)


def run(FP, mode, alpha=0.5, label=''):
    """5 折交叉验证：每折用其他折的同人对估 Σ，在本折的对上打分。"""
    res = []
    for k in range(NF):
        tr = [(a, b) for (a, b) in intra if fold[a['sid']] != k and fold[b['sid']] != k]
        S = fit_sigma(FP, tr, mode, alpha)
        Wdiag[:] = 1.0 / np.maximum(np.diag(S), 1e-6)
        Minv[:] = np.linalg.inv(S)
        d = sampler(FP, mode, alpha)
        A = [d(FP[a['sid']], FP[b['sid']]) for (a, b) in intra if fold[a['sid']] == k and fold[b['sid']] == k]
        B = [d(FP[a['sid']], FP[b['sid']]) for (a, b) in inter_co if fold[a['sid']] == k and fold[b['sid']] == k]
        r = auc_er(A, B)
        if r: res.append(r)
    A = [d(FP[a['sid']], FP[b['sid']]) for (a, b) in intra] if False else None
    # 合并口径：所有折的分数汇总（阈值不统一，仅用于看分布）
    allA, allB = [], []
    for k in range(NF):
        tr = [(a, b) for (a, b) in intra if fold[a['sid']] != k and fold[b['sid']] != k]
        S = fit_sigma(FP, tr, mode, alpha)
        Wdiag[:] = 1.0 / np.maximum(np.diag(S), 1e-6)
        Minv[:] = np.linalg.inv(S)
        d = sampler(FP, mode, alpha)
        allA += [d(FP[a['sid']], FP[b['sid']]) for (a, b) in intra if fold[a['sid']] == k and fold[b['sid']] == k]
        allB += [d(FP[a['sid']], FP[b['sid']]) for (a, b) in inter_co if fold[a['sid']] == k and fold[b['sid']] == k]
    pooled = auc_er(allA, allB)
    print('  %-26s 5折 AUC %s | 合并 AUC %.3f EER %5.1f%% | 同人中位%7.2f p95%7.2f 最大%7.2f '
          '异人最小%7.2f p5%7.2f'
          % (label, ' '.join('%.3f' % r['auc'] for r in res), pooled['auc'], pooled['eer'],
             pooled['a50'], pooled['a95'], pooled['amax'], pooled['bmin'], pooled['b05']))
    return pooled


Wdiag = np.ones(D)
Minv = np.eye(D)

print('\n===== A. 距离族（mean 估计器）=====')
FP = build_fp('mean')
run(FP, 'cos', label='夹角（现行）')
run(FP, 'euc', label='欧氏（不白化）')
run(FP, 'diag', label='逐维白化')
for al in (0.3, 0.5, 0.7, 0.9):
    run(FP, 'full', alpha=al, label='全协方差 收缩α=%.1f' % al)

print('\n===== B. 估计器 × 逐维白化 =====')
for est in ('mean', 'med', 'm6', 'm14'):
    run(build_fp(est), 'diag', label='%s + 逐维白化' % est)

print('\n===== C. 最优组合的前 2:00 / 后 0:50（训练用全部 tune，测试用 val）=====')
FP = build_fp('mean')
tr = [(a, b) for (a, b) in intra if phase_of(a, b) == 'tune']
for mode, al in (('diag', 0), ('full', 0.5)):
    S = fit_sigma(FP, tr, mode, al)
    Wdiag[:] = 1.0 / np.maximum(np.diag(S), 1e-6); Minv[:] = np.linalg.inv(S)
    d = sampler(FP, mode, al)
    for ph in ('tune', 'val'):
        A = [d(FP[a['sid']], FP[b['sid']]) for (a, b) in intra if phase_of(a, b) == ph]
        B = [d(FP[a['sid']], FP[b['sid']]) for (a, b) in inter_co if phase_of(a, b) == ph]
        r = auc_er(A, B)
        if r:
            print('  %-14s %-4s n同%3d/异%3d AUC %.3f EER %5.1f%% 阈%7.2f | 同人最大%7.2f 异人最小%7.2f 裕度%+7.2f'
                  % (mode + ('' if mode == 'diag' else '%.1f' % al), ph, r['nA'], r['nB'], r['auc'],
                     r['eer'], r['th'], r['amax'], r['bmin'], r['bmin'] - r['amax']))
