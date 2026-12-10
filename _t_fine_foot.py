# -*- coding: utf-8 -*-
"""8/6/4/1 vs 8/6/4/2：脚 2 段改 1 段，到底动了什么（2026-12-10 12:4x）

只回答一个问题：脚部两段合一带来的 +0.9 余量，是「普遍更稳」还是「两个极值对换了位置」。
做法：
  1. 找出两种口径下「同人最远 / 异人最近」是哪两对，是否同一对；
  2. 把每一对的平方距离按部位拆开（脚 vs 其余），看脚贡献多少；
  3. 统计脚部两段的跨帧抖动（同人同段内，逐帧值相对段中位的偏差）。
"""
from itertools import combinations

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5
MIN_PX = 8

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

PARTS = [('躯干', 0, NF_T), ('大腿L', NF_T, NF_T + NF_L), ('大腿R', NF_T + NF_L, NF_T + 2 * NF_L),
         ('小腿L', NF_T + 2 * NF_L, NF_T + 3 * NF_L), ('小腿R', NF_T + 3 * NF_L, NF_T + 4 * NF_L),
         ('脚L', NF_T + 4 * NF_L, NF_T + 4 * NF_L + NF_F),
         ('脚R', NF_T + 4 * NF_L + NF_F, NF_T + 4 * NF_L + 2 * NF_F)]


def groups_of(n_t, n_th, n_sh, n_f):
    g, names, part_of = [], [], []
    for part, a, b in PARTS:
        k = n_t if part == '躯干' else (n_th if part.startswith('大腿') else
                                       (n_sh if part.startswith('小腿') else n_f))
        step = (b - a) // k
        for j in range(k):
            g.append(list(range(a + j * step, a + (j + 1) * step)))
            names.append('%s%d' % (part, j))
            part_of.append(part)
    return g, names, part_of


def build(groups):
    nseg = len(groups)
    FP = np.full((len(segs), nseg * 3), np.nan, np.float32)
    VAL = np.zeros((len(segs), nseg * 3), bool)
    for sx in segs:
        ks = sx['ks']
        for gi, ix in enumerate(groups):
            w = FN[np.ix_(ks, ix)]
            c = w.sum(1)
            s = np.nansum(F[np.ix_(ks, ix)] * w[:, :, None], axis=1)
            ok = c >= MIN_PX
            if not ok.any():
                continue
            v = np.full((len(ks), 3), np.nan, np.float32)
            v[ok] = s[ok] / c[ok, None]
            keep = np.isfinite(v[:, 0])
            FP[sx['sid'], 3 * gi:3 * gi + 3] = np.median(v[keep], 0)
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


def per_pair(FP_, VAL_, w, part_of):
    dim = FP_.shape[1]
    out = {}
    for name, pairs in (('intra', intra), ('inter', inter)):
        arr = np.full(len(pairs), np.nan)
        by_part = np.zeros((len(pairs), len(PARTS)))
        for n_, (a, b) in enumerate(pairs):
            u, v = FP_[a['sid']], FP_[b['sid']]
            m = VAL_[a['sid']] & VAL_[b['sid']] & np.isfinite(u) & np.isfinite(v)
            k = int(m.sum())
            if k < max(2, min(8, dim)):
                continue
            q = ((u[m] - v[m]) ** 2) * w[m]
            arr[n_] = np.sqrt(q.sum() * (dim / k))
            for pi, part in enumerate([p[0] for p in PARTS]):
                sel = np.array([part_of[j] == part for j in range(dim // 3)], bool).repeat(3)
                by_part[n_, pi] = q[sel[m]].sum()
        out[name] = (arr, by_part)
    return out


def nm(sx):
    return '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])


for tag, nt, nth, nsh, nf in (('8/6/4/2', 8, 6, 4, 2), ('8/6/4/1', 8, 6, 4, 1)):
    g, names, part_of = groups_of(nt, nth, nsh, nf)
    FP_, VAL_ = build(g)
    w = sigma_full(FP_, VAL_)
    R = per_pair(FP_, VAL_, w, part_of)
    A, BA = R['intra']
    B, BB = R['inter']
    ia, ib = int(np.nanargmax(A)), int(np.nanargmin(B))
    print('=' * 96)
    print('%s  %d 维' % (tag, FP_.shape[1]))
    print('  同人最远 %.2f  %s vs %s' % (A[ia], nm(intra[ia][0]), nm(intra[ia][1])))
    print('  异人最近 %.2f  %s vs %s' % (B[ib], nm(inter[ib][0]), nm(inter[ib][1])))
    print('  余量 %+.2f' % (B[ib] - A[ia]))
    print('  同人最远那对的平方和拆解（占总平方和 %）：')
    tot = BA[ia].sum()
    for pi, (part, _, _) in enumerate(PARTS):
        if BA[ia, pi] > 0:
            print('     %-5s %5.1f%%' % (part, 100 * BA[ia, pi] / tot))
    print('  异人最近那对的平方和拆解：')
    tot = BB[ib].sum()
    for pi, (part, _, _) in enumerate(PARTS):
        if BB[ib, pi] > 0:
            print('     %-5s %5.1f%%' % (part, 100 * BB[ib, pi] / tot))
    # 脚段整体：同人/异人距离的脚贡献占比中位数
    for nm_, (D_, BD_) in (('同人对', (A, BA)), ('异人同场对', (B, BB))):
        ok = np.isfinite(D_)
        feet = BD_[ok][:, 5] + BD_[ok][:, 6]
        tot_ = BD_[ok].sum(1)
        print('  %s：脚 L+R 占平方和的中位 %.1f%%，p90 %.1f%%'
              % (nm_, 100 * np.median(feet / np.maximum(tot_, 1e-9)),
                 100 * np.percentile(feet / np.maximum(tot_, 1e-9), 90)))
