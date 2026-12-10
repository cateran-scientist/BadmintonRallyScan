# -*- coding: utf-8 -*-
"""按段自助法：余量的稳定性（2026-12-10 12:5x）

EER 全为 0，只能比「余量 = 异人最近 − 同人最远」。
余量由两个极值决定，极值天生不稳，所以按段重抽 400 次，看余量的分布。
（σ 固定用全量拟合值，只重抽段集合 —— 衡量的是「换一段素材结论会不会翻」。）
"""
from itertools import combinations

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5
MIN_PX = 8
NBOOT = 400
RNG = np.random.default_rng(20261210)

z = np.load(P.out('fine_seg_%s.npz' % VAR), allow_pickle=True)
F, FN, META = z['f'], z['fn'], z['meta']
NF_T, NF_L, NF_F = int(z['nf_t']), int(z['nf_l']), int(z['nf_f'])
FN = FN.astype(np.float32)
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
NSEG = len(segs)

PARTS = [('t', 0, NF_T), ('thL', NF_T, NF_T + NF_L), ('thR', NF_T + NF_L, NF_T + 2 * NF_L),
         ('shL', NF_T + 2 * NF_L, NF_T + 3 * NF_L), ('shR', NF_T + 3 * NF_L, NF_T + 4 * NF_L),
         ('fL', NF_T + 4 * NF_L, NF_T + 4 * NF_L + NF_F),
         ('fR', NF_T + 4 * NF_L + NF_F, NF_T + 4 * NF_L + 2 * NF_F)]


def groups_of(n_t, n_th, n_sh, n_f):
    g = []
    for tag, a, b in PARTS:
        k = {'t': n_t, 'thL': n_th, 'thR': n_th, 'shL': n_sh, 'shR': n_sh, 'fL': n_f, 'fR': n_f}[tag]
        step = (b - a) // k
        for j in range(k):
            g.append(list(range(a + j * step, a + (j + 1) * step)))
    return g


def build(groups):
    nseg = len(groups)
    FP = np.full((NSEG, nseg * 3), np.nan, np.float32)
    VAL = np.zeros((NSEG, nseg * 3), bool)
    for sx in segs:
        ks = sx['ks']
        VV = np.full((len(ks), nseg, 3), np.nan, np.float32)
        for gi, ix in enumerate(groups):
            w = FN[np.ix_(ks, ix)]
            c = w.sum(1)
            s = np.nansum(F[np.ix_(ks, ix)] * w[:, :, None], axis=1)
            ok = c >= MIN_PX
            VV[ok, gi] = s[ok] / c[ok, None]
        for gi in range(nseg):
            v = VV[:, gi, :]
            ok = np.isfinite(v[:, 0])
            if ok.any():
                FP[sx['sid'], 3 * gi:3 * gi + 3] = np.median(v[ok], 0)
                VAL[sx['sid'], 3 * gi:3 * gi + 3] = True
    return FP, VAL


def sigma_full(FP_, VAL_):
    DW = FP_.shape[1]
    s = np.zeros(DW); c = np.zeros(DW)
    for (a, b) in intra:
        m = VAL_[a['sid']] & VAL_[b['sid']]
        d = FP_[a['sid']] - FP_[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2))
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def dists(FP_, VAL_, w, metric):
    """返回 (intra 距离数组, inter 距离数组)，与 intra/inter 顺序一一对应"""
    dim = FP_.shape[1]
    out = []
    for pairs in (intra, inter):
        arr = np.full(len(pairs), np.nan)
        for n_, (a, b) in enumerate(pairs):
            u, v = FP_[a['sid']], FP_[b['sid']]
            m = VAL_[a['sid']] & VAL_[b['sid']] & np.isfinite(u) & np.isfinite(v)
            k = int(m.sum())
            if k < max(2, min(8, dim)):
                continue
            if metric == 'E':
                arr[n_] = np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim / k))
            else:
                ww = w[m]; uu = u[m]; vv = v[m]
                su = (uu * uu * ww).sum(); sv = (vv * vv * ww).sum()
                if su < 1e-12 or sv < 1e-12:
                    continue
                arr[n_] = np.degrees(np.arccos(np.clip((uu * vv * ww).sum() / np.sqrt(su * sv), -1, 1)))
        out.append(arr)
    return out


CONF = [('8/4/4/2 现行', 8, 4, 4, 2), ('8/6/4/2 只细大腿', 8, 6, 4, 2),
        ('8/6/4/1 你要的', 8, 6, 4, 1), ('8/6/8/3', 8, 6, 8, 3)]
print('按段重抽 %d 次；σ 固定全量。样本 %d 段' % (NBOOT, NSEG))
print()
print('%-20s %-6s %-30s %-30s' % ('分段', '距离', '余量 中位[5%,95%]', '重抽里余量>0 的比例'))
for tag, nt, nth, nsh, nf in CONF:
    g = groups_of(nt, nth, nsh, nf)
    FP_, VAL_ = build(g)
    w = sigma_full(FP_, VAL_)
    A0, B0 = dists(FP_, VAL_, w, 'E')
    A1, B1 = dists(FP_, VAL_, w, 'C')
    ia = np.array([[a['sid'], b['sid']] for a, b in intra])
    ib = np.array([[a['sid'], b['sid']] for a, b in inter])
    for metric, (A, B) in (('欧氏', (A0, B0)), ('夹角', (A1, B1))):
        ok_a = np.isfinite(A); ok_b = np.isfinite(B)
        margins = []
        for _ in range(NBOOT):
            pick = RNG.random(NSEG) < 1.0
            sel = np.zeros(NSEG, bool)
            sel[RNG.integers(0, NSEG, NSEG)] = True      # 有放回重抽 47 段
            ma = ok_a & sel[ia[:, 0]] & sel[ia[:, 1]]
            mb = ok_b & sel[ib[:, 0]] & sel[ib[:, 1]]
            if ma.sum() < 30 or mb.sum() < 15:
                continue
            margins.append(B[mb].min() - A[ma].max())
        margins = np.array(margins)
        print('%-20s %-6s %+7.2f [%+7.2f, %+7.2f]           %5.1f%%'
              % (tag, metric, np.median(margins), np.percentile(margins, 5),
                 np.percentile(margins, 95), 100 * (margins > 0).mean()))
