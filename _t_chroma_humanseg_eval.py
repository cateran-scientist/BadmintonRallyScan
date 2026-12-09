# -*- coding: utf-8 -*-
"""掩膜形状 A/B：骨架圆盘（M0） vs 人形分割掩膜（M1 硬交集 / M2 软权重）

口径完全复用 §30B.6：34 段 × (a,b)、段内跨帧置信度加权中值、逐维白化欧氏、
段 ≥20 帧、**严格交叉验证**（每对只评一次；σ 只用两折都不涉及的同人对）。

缺失维的处理：某段某维若「人形内像素 <15」则该维无效；距离只在两段都有效的维上算，
并乘 (68/有效维数) 折算回 68 维尺度，避免「维少 ⇒ d 天然小」的偏置。

用法：python _t_chroma_humanseg_eval.py
"""
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20
MIN_IN = 15
NF = 5
LAMBDAS = (0.15, 0.35, 0.60)

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; NA = z['na']; NI = z['ni']; MA = z['ma']; MI = z['mi']; CN = z['cn']
DET = z['det']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D = NS * 2
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])

frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
bwp = META[:, 6]

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < MIN_SEG:
        continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]),
                     ks=ks, bw=float(np.median(bwp[ks]))))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])

intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def wmed(V, W, ok):
    """逐维加权中值；无效帧权重置 0。V/W/ok 形状 (n, D)。"""
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v)
        v = v[o]; w = w[o]
        cw = np.cumsum(w)
        half = cw[-1] / 2.0
        i = int(min(len(v) - 1, (cw < half).sum()))
        out[j] = v[i]
    return out


def build(field_v, field_n, min_px, lam=None):
    """返回 FP (n_seg, D) 与 valid (n_seg, D)。lam 不为 None 时走 M2 软权重。"""
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        V = field_v[ks].reshape(len(ks), D).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(2, 1).astype(np.float32)
        okN = (N >= min_px).repeat(2, 1)
        if lam is None:
            Vv = V
        else:
            nin = N.astype(np.float32).repeat(2, 1)
            # 全像素均值从 ma/na 还原
            Vall = MA[ks].reshape(len(ks), D).astype(np.float32)
            nall = NA[ks].astype(np.float32).repeat(2, 1)
            den = (1 - lam) * nin + lam * nall
            Vv = np.where(nin[:, :] > 0, ((1 - lam) * nin * V + lam * nall * Vall) /
                          np.maximum(1e-6, den), Vall)
            Vv = np.where((N >= min_px).repeat(2, 1), Vv, np.nan)
        ok = okN & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, Vv, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


WCACHE = {}


def sigma_w(FP, VAL, skip):
    s = np.zeros(D); c = np.zeros(D)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL[a['sid']] & VAL[b['sid']]
        d = FP[a['sid']] - FP[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    s2 = np.where(np.isfinite(s2), s2, mu)
    s2 = s2 + 0.1 * mu + 0.0025
    return 1.0 / s2


def dist(u, v, w, mu_, mv_):
    m = mu_ & mv_ & np.isfinite(u) & np.isfinite(v)
    k = int(m.sum())
    if k < 8:
        return np.nan, k
    return float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (D / k))), k


def eer(A, B, lo=2.0, hi=60.0):
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    if len(A) == 0 or len(B) == 0:
        return dict(e=np.nan, th=np.nan, auc=np.nan, amax=np.nan, bmin=np.nan, a95=np.nan)
    auc = float((B[:, None] > A[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(lo, hi, 900):
        e = ((A > th).mean() + (B <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    return dict(e=100 * best[0], th=best[1], auc=auc, amax=float(A.max()),
                bmin=float(B.min()), a95=float(np.percentile(A, 95)), nA=len(A), nB=len(B))


def run(tag, FP, VAL, verbose=False):
    """严格口径：每对归 max(折a,折b)，σ 不使用这两折。"""
    WCACHE.clear()
    A = []; B = []; kv = []
    for (a, b) in intra + inter:
        kk = (int(fold[a['sid']]), int(fold[b['sid']]))
        k = tuple(sorted(set(kk)))
        if k not in WCACHE:
            WCACHE[k] = sigma_w(FP, VAL, set(kk))
        d, nk = dist(FP[a['sid']], FP[b['sid']], WCACHE[k], VAL[a['sid']], VAL[b['sid']])
        kv.append(nk)
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    nna = int((~np.isfinite(A)).sum()); nnb = int((~np.isfinite(B)).sum())
    m = eer(A, B)
    ndim = float(np.median(kv))
    print('%-22s EER %5.2f%%  AUC %.3f  阈 %6.2f  同人max %6.2f  异人min %6.2f  裕度 %+6.2f  有效维中位 %d'
          % (tag, m['e'], m['auc'], m['th'], m['amax'], m['bmin'], m['bmin'] - m['amax'], ndim)
          + ('  剔除 %d 对(维不足)' % (nna + nnb) if (nna + nnb) else ''))
    if verbose:
        # 翻转清单
        th = m['th']
        bad_a = [(A[i], intra[i]) for i in range(len(A)) if A[i] > th]
        bad_b = [(B[i], inter[i]) for i in range(len(B)) if B[i] <= th]
        print('    同人漏判 %d 对：' % len(bad_a))
        for v, (a, b) in sorted(bad_a, reverse=True)[:12]:
            print('      %5.2f  #%d(%s %d-%d) vs #%d(%s %d-%d)'
                  % (v, a['tid'], HN[a['who']], a['f0'], a['f1'],
                     b['tid'], HN[b['who']], b['f0'], b['f1']))
        print('    异人误合 %d 对：' % len(bad_b))
        for v, (a, b) in sorted(bad_b)[:12]:
            print('      %5.2f  #%d(%s %d-%d) vs #%d(%s %d-%d)'
                  % (v, a['tid'], HN[a['who']], a['f0'], a['f1'],
                     b['tid'], HN[b['who']], b['f0'], b['f1']))
    return m, A, B, kv


print('段 %d（≥%d 帧）/ 同人对 %d / 异人同场对 %d' % (len(segs), MIN_SEG, len(intra), len(inter)))
print('整检测级 mask 覆盖：骨架并集 %.1f%% 落在人形内（中位）'
      % (100 * np.median(DET[:, 2] / np.maximum(1, DET[:, 1]))))
na_t = NA.sum(); ni_t = NI.sum()
print('段-帧级：人形内像素/全像素 中位 %.1f%%；判无数据（<%d px）%.1f%%'
      % (100 * np.median(NI[NI > 0] / np.maximum(1, NA[NI > 0])), MIN_IN,
         100 * (NI < MIN_IN).mean()))
print('可用维数（每段，中位 / 最少）：%d / %d'
      % (int(np.median((NI >= MIN_IN).sum(1))), int((NI >= MIN_IN).sum(1).min())))
print()

FP0, V0 = build(MA, NA, 1)
r0 = run('M0 现行（骨架圆盘）', FP0, V0, verbose=True)
print()
FP1, V1 = build(MI, NI, MIN_IN)
r1 = run('M1 硬交集（人形内）', FP1, V1, verbose=True)
print()
for lam in LAMBDAS:
    FP2, V2 = build(MI, NI, MIN_IN, lam=lam)
    run('M2 软权重 λ=%.2f' % lam, FP2, V2)
