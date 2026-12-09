# -*- coding: utf-8 -*-
"""去掉头、换 M1：四个口径的严格交叉验证 A/B（2026-12-09 23:2x）

用户决策（12-09 23:0x）：
  0. 「M0 和 M1 区别不大，M1 理论上至少不差，废弃 M0 换成 M1」
  1. 「头应该去掉。一个人的正面和反面不一样，每个人的正反面区别并不大，徒增烦恼」

本脚本在同一批段上算四个口径（其余条件完全不变，只改「用哪些段」「用哪套掩膜」）：
  M0-68  现行基线（骨架圆盘，34 段含头）
  M0-64  去头（32 段，去掉 head0/head1）
  M1-68  人形分割掩膜（34 段含头）
  M1-64  人形掩膜 + 去头
评价口径与 §31.4 完全相同：严格交叉验证（σ 只用两折都不涉及的同人对）+ 段长 ≥20 帧。

只读 `sig/chroma_humanseg_ylp640_256.npz`。
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20
MIN_IN = 15
NF = 5

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA, MI, CN = z['meta'], z['na'], z['ni'], z['ma'], z['mi'], z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D = NS * 2
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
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

HEAD = set(['head0', 'head1'])
KEEP_HEAD = np.array([nm not in HEAD for nm in NAMES])     # 32 段的段级掩码


def wmed(V, W, ok):
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v)
        v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


def build(field_v, field_n, min_px):
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        V = field_v[ks].reshape(len(ks), D).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(2, 1).astype(np.float32)
        ok = (N >= min_px).repeat(2, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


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
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def run(tag, FP, VAL, dim_act, verbose=False):
    A = []; B = []; cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(FP, VAL, set(kk))
        w = cache[kk]
        u, v = FP[a['sid']], FP[b['sid']]
        m = VAL[a['sid']] & VAL[b['sid']] & np.isfinite(u) & np.isfinite(v)
        k = int(m.sum())
        d = float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim_act / k))) if k >= 8 else np.nan
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    auc = float((Bf[:, None] > Af[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(2, 60, 900):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    th = best[1]
    print('%-10s EER %5.2f%%  AUC %.4f  阈 %6.2f  同人max %6.2f  异人min %6.2f  漏判 %2d  误合 %2d'
          % (tag, 100 * best[0], auc, th, Af.max(), Bf.min(), int((A > th).sum()), int((B <= th).sum())))
    if verbose:
        nm = lambda sx: '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
        print('    漏判：' + '; '.join('%s vs %s %.2f' % (nm(intra[i][0]), nm(intra[i][1]), A[i])
                                       for i in np.where(A > th)[0]))
        print('    误合：' + '; '.join('%s vs %s %.2f' % (nm(inter[i][0]), nm(inter[i][1]), B[i])
                                       for i in np.where(B <= th)[0]))
    return best[0], th


print('段 %d（≥%d 帧）/ 同人对 %d / 异人同场对 %d' % (len(segs), MIN_SEG, len(intra), len(inter)))
print()

res = {}
for tag, fv, fn, mpx in (('M0', MA, NA, 1), ('M1', MI, NI, MIN_IN)):
    FP, VAL = build(fv, fn, mpx)
    res[tag + '-68'] = run(tag + '-68', FP, VAL, D, verbose=(tag == 'M1'))
    V2 = VAL.copy()
    for j, nm in enumerate(NAMES):
        if nm in HEAD:
            V2[:, 2 * j:2 * j + 2] = False
    res[tag + '-64'] = run(tag + '-64', FP, V2, (NS - 2) * 2)

print()
print('去头的代价/收益（EER 百分点，负数=更好）：')
for tag in ('M0', 'M1'):
    d = 100 * (res[tag + '-64'][0] - res[tag + '-68'][0])
    print('  %s  含头 %5.2f%% → 去头 %5.2f%%   Δ %+5.2f pp'
          % (tag, 100 * res[tag + '-68'][0], 100 * res[tag + '-64'][0], d))
