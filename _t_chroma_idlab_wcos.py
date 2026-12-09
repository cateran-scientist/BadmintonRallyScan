# -*- coding: utf-8 -*-
"""用户的想法：先按轴做线性缩放（白化），**再**算两条射线夹角。

数学上：x'_i = x_i / σ_i，然后
    cos = Σ x'_i y'_i / (|x'| |y'|)
        = Σ (x_i y_i / σ_i²) / ( sqrt(Σ x_i²/σ_i²) · sqrt(Σ y_i²/σ_i²) )
也就是「加权余弦」，权重 w_i = 1/σ_i²。
对照：
  A. 夹角（原始，现行）        —— 只归一化方向
  B. **白化后夹角**（本次要试） —— 先缩放再归一化方向
  C. 白化欧氏（定稿）          —— 缩放后量距离，保留长度
5 折交叉验证口径与 _t_chroma_idlab_len.py 完全一致（σ 只用别的折的同人对估）。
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
        segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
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


def pairs_of(segs):
    intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
    inter = [(a, b) for a, b in combinations(segs, 2)
             if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
    return intra, inter


def eer(A, B, lo=None, hi=None):
    A = np.asarray(A, float); B = np.asarray(B, float)
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    auc = float((B[:, None] > A[None, :]).mean() + 0.5 * (B[:, None] == A[None, :]).mean())
    vs = np.unique(np.concatenate([A, B]))
    ths = (vs[:-1] + vs[1:]) / 2
    if len(ths) > 600:
        ths = ths[np.linspace(0, len(ths) - 1, 600).astype(int)]
    err = np.array([(A > t).mean() + (B <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(auc=auc, e=100 * float(err[k]), th=float(ths[k]),
                amax=float(A.max()), a95=float(np.percentile(A, 95)), a50=float(np.median(A)),
                bmin=float(B.min()), b05=float(np.percentile(B, 5)))


def cosang(u, v):
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-9 or nv < 1e-9:
        return np.nan
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv)))))


def wcosang(u, v, w):
    su = float((u * u * w).sum()); sv = float((v * v * w).sum())
    if su < 1e-12 or sv < 1e-12:
        return np.nan
    c = float((u * v * w).sum()) / math.sqrt(su * sv)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def wdist(u, v, w):
    return float(np.sqrt((((u - v) ** 2) * w).sum()))


RNG = np.random.default_rng(7)
print('%-6s %-20s %-20s %-20s %-20s' % ('最短段', 'A 原始夹角', 'B 白化后夹角', 'C 白化欧氏', 'D 方向+距离'))
print('%-6s %-20s %-20s %-20s %-20s' % ('', 'AUC / EER / 裕度', 'AUC / EER / 裕度', 'AUC / EER / 裕度', 'AUC / EER / 裕度'))
print('-' * 90)

STORE = {}
for MIN in (12, 20, 30, 45):
    segs, FP = build(MIN)
    intra, inter = pairs_of(segs)
    NF = 5
    fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
    res = {k: [[], [], None] for k in ('A', 'B', 'C', 'D')}
    foldauc = {k: [] for k in ('A', 'B', 'C', 'D')}
    for k in range(NF):
        tr = [FP[a['sid']] - FP[b['sid']] for (a, b) in intra
              if fold[a['sid']] != k and fold[b['sid']] != k]
        S = np.stack(tr); sig2 = (S ** 2).mean(0)
        lam = sig2.mean()
        w = 1.0 / (sig2 + 0.1 * lam + 0.0025)
        # 融合项 D：距离与夹角各按「训练折同人分布」标准化后相加
        trA = np.array([cosang(FP[a['sid']], FP[b['sid']]) for (a, b) in intra
                        if fold[a['sid']] != k and fold[b['sid']] != k])
        trC = np.array([wdist(FP[a['sid']], FP[b['sid']], w) for (a, b) in intra
                        if fold[a['sid']] != k and fold[b['sid']] != k])
        mA, sA = float(np.nanmean(trA)), float(np.nanstd(trA)) + 1e-6
        mC, sC = float(np.nanmean(trC)), float(np.nanstd(trC)) + 1e-6
        # 只用本折的段（两段都在第 k 组）打分
        for (a, b) in intra:
            if fold[a['sid']] != k or fold[b['sid']] != k:
                continue
            u, v = FP[a['sid']], FP[b['sid']]
            res['A'][0].append(cosang(u, v))
            res['B'][0].append(wcosang(u, v, w))
            res['C'][0].append(wdist(u, v, w))
            res['D'][0].append((cosang(u, v) - mA) / sA + (wdist(u, v, w) - mC) / sC)
        for (a, b) in inter:
            if fold[a['sid']] != k or fold[b['sid']] != k:
                continue
            u, v = FP[a['sid']], FP[b['sid']]
            res['A'][1].append(cosang(u, v))
            res['B'][1].append(wcosang(u, v, w))
            res['C'][1].append(wdist(u, v, w))
            res['D'][1].append((cosang(u, v) - mA) / sA + (wdist(u, v, w) - mC) / sC)
    line = '%-6d' % MIN
    for kk in ('A', 'B', 'C', 'D'):
        m = eer(res[kk][0], res[kk][1])
        res[kk][2] = m
        line += ' %-20s' % ('%.3f / %4.1f%% / %+5.1f' % (m['auc'], m['e'], m['bmin'] - m['a95']))
    print(line)
    STORE[MIN] = (segs, FP, intra, inter, res)

# ---------------- 细看 20 帧口径与那几对 ----------------
for MIN in (12, 20):
    segs, FP, intra, inter, res = STORE[MIN]
    print('\n===== MIN=%d：分项 =====' % MIN)
    for kk, nm in (('A', '原始夹角'), ('B', '白化后夹角'), ('C', '白化欧氏'), ('D', '方向+距离')):
        m = res[kk][2]
        print('  %-10s 同人 最大 %7.2f  p95 %7.2f 中位 %7.2f | 异人 最小 %7.2f p5 %7.2f | 阈 %7.2f'
              % (nm, m['amax'], m['a95'], m['a50'], m['bmin'], m['b05'], m['th']))
    # 找 #28/#43 与 #1/#3
    def find(t, f0):
        return [s for s in segs if s['tid'] == t and s['f0'] == f0]
    for (t1, f1_, t2, f2_, tag) in ((28, 2997, 43, 5084, '同人 #28/#43'), (1, 0, 3, 0, '异人 #1/#3')):
        s1 = find(t1, f1_); s2 = find(t2, f2_)
        if not s1 or not s2:
            print('  %s：MIN=%d 下有一段不足 %d 帧，跳过' % (tag, MIN, MIN))
            continue
        u, v = FP[s1[0]['sid']], FP[s2[0]['sid']]
        tr = [FP[a['sid']] - FP[b['sid']] for (a, b) in intra]
        S = np.stack(tr); sig2 = (S ** 2).mean(0); lam = sig2.mean()
        w = 1.0 / (sig2 + 0.1 * lam + 0.0025)
        print('  %s：原始夹角 %6.1f° → 白化后夹角 %6.1f° ｜ 白化欧氏 %6.2f'
              % (tag, cosang(u, v), wcosang(u, v, w), wdist(u, v, w)))
