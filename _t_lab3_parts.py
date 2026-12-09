# -*- coding: utf-8 -*-
"""按「身体片区」切片比较：手臂到底该不该进指纹？（2026-12-10 02:4x）

用户 12-10 02:2x：
  「左臂和右臂衣服不对称，所以他侧身/正面/反面看到的不一样。所以掩膜里面其实可以只留下
    躯干和腿脚，每个分更多段增加解析度。」

本脚本用现有 `chroma_lab3` 缓存（34 段 × L,a,b，M0 口径）做列切片，回答「去掉手臂会怎样」：
  G34     全部 34 段
  -head   去头
  -arm    去臂（uarm+farm 12 段）
  -arm-h  去臂去头
  躯干+腿脚  20 段
  躯干+大腿  10 段
  只躯干     4 段
严格交叉验证与 §31.10 完全一致。
"""
from itertools import combinations
from pathlib import Path

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5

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
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
D3 = NS * 3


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


def sigma_w(FP_, VAL_, skip):
    DW = FP_.shape[1]
    s = np.zeros(DW); c = np.zeros(DW)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL_[a['sid']] & VAL_[b['sid']]
        d = FP_[a['sid']] - FP_[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def run(tag, f, v, dim_act, verbose=False):
    A = []; B = []; cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(f, v, set(kk))
        w = cache[kk]
        u, ww = f[a['sid']], f[b['sid']]
        m = v[a['sid']] & v[b['sid']] & np.isfinite(u) & np.isfinite(ww)
        k = int(m.sum())
        d = float(np.sqrt((((u[m] - ww[m]) ** 2) * w[m]).sum() * (dim_act / k))) if k >= 8 else np.nan
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    auc = float((Bf[:, None] > Af[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(2, 80, 1600):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    th = best[1]
    print('%-16s %3d 维  EER %5.2f%%  AUC %.4f  阈 %5.2f  同人max %6.2f  异人min %6.2f  漏 %2d  误合 %2d'
          % (tag, dim_act, 100 * best[0], auc, th, Af.max(), Bf.min(), int((A > th).sum()), int((B <= th).sum())))
    if verbose:
        nm = lambda sx: '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
        for i in np.where(A > th)[0]:
            print('    漏判 %s vs %s  %.2f' % (nm(intra[i][0]), nm(intra[i][1]), A[i]))
        for i in np.where(B <= th)[0]:
            print('    误合 %s vs %s  %.2f' % (nm(inter[i][0]), nm(inter[i][1]), B[i]))
    return best[0]


def cols(pred):
    idx = [3 * j + c for j in range(NS) if pred(NAMES[j]) for c in (0, 1, 2)]
    return FP[:, idx], VAL[:, idx], len(idx)


ARM = lambda nm: nm.startswith('uarm') or nm.startswith('farm')
HEAD = lambda nm: nm.startswith('head')
print('段 %d / 同人对 %d / 异人同场对 %d' % (len(segs), len(intra), len(inter)))
print()
run('G34 全部', *cols(lambda nm: True))
run('-头', *cols(lambda nm: not HEAD(nm)))
run('-臂', *cols(lambda nm: not ARM(nm)))
run('-臂-头', *cols(lambda nm: not ARM(nm) and not HEAD(nm)))
run('躯干+腿脚', *cols(lambda nm: not ARM(nm) and not HEAD(nm)))
run('躯干+大腿', *cols(lambda nm: nm.startswith('torso') or nm.startswith('thigh')))
run('只躯干', *cols(lambda nm: nm.startswith('torso')))
run('只臂', *cols(lambda nm: ARM(nm)))
print()
KEEP = [j for j in range(NS) if not ARM(NAMES[j]) and not HEAD(NAMES[j])]
run('-臂-头(仅L)', FP[:, [3 * j for j in KEEP]], VAL[:, [3 * j for j in KEEP]], len(KEEP))
run('-臂-头(仅ab)', FP[:, [3 * j + c for j in KEEP for c in (1, 2)]],
    VAL[:, [3 * j + c for j in KEEP for c in (1, 2)]], 2 * len(KEEP))
