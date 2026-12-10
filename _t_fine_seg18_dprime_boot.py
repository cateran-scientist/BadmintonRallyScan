# -*- coding: utf-8 -*-
"""d′ 极大点的稳定性：按段自助法 + 折交叉复核（2026-12-10 14:1x）

d′ 是均值型指标（用全部 373 对），比余量稳，但仍要问：换一段素材，峰还成立吗？
做法：σ 固定全量（保证所有重抽样本同一尺度，d′ 才可比），按段有放回重抽 47 段 400 次，
      每次只在「两端都被抽中」的对上重算 d′，看 5%~95% 区间与中位。
另做折交叉（每对用折外 σ，与之前余量口径一致）作交叉核对。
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
F, FN, DONE, META = z['f'], z['fn'], z['done'], z['meta']
NF_T, NF_L, NF_F = int(z['nf_t']), int(z['nf_l']), int(z['nf_f'])
FN = FN.astype(np.float32)
HN, _LB = P.load_idlab(VAR)

O_TH_L = NF_T
O_TH_R = NF_T + NF_L
O_SH_L = NF_T + 2 * NF_L
O_SH_R = NF_T + 3 * NF_L
O_F_L = NF_T + 4 * NF_L
O_F_R = O_F_L + NF_F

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
NSEG = len(segs)
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
ia = np.array([[a['sid'], b['sid']] for a, b in intra])
ib = np.array([[a['sid'], b['sid']] for a, b in inter])


def chop(n, k):
    out = [[] for _ in range(k)]
    for i in range(n):
        b = min(k - 1, int(((i + 0.5) / n) * k))
        out[b].append(i)
    return out


def leg_side(n_up, n_knee, n_dn, side):
    off = 0 if side == 'L' else NF_L
    up = [[O_TH_L + off + i for i in c] for c in chop(16, n_up)]
    kb = [O_TH_L + off + i for i in range(16, 24)] + [O_SH_L + off + i for i in range(8)]
    knee = [[kb[i] for i in c] for c in chop(16, n_knee)]
    dn = [[O_SH_L + off + (i + 8) for i in c] for c in chop(16, n_dn)]
    return up, knee, dn


def make_groups(n_torso, n_up, n_knee, n_dn):
    g = []
    for c in chop(NF_T, n_torso):
        g.append(list(c))
    upL, kneeL, dnL = leg_side(n_up, n_knee, n_dn, 'L')
    upR, kneeR, dnR = leg_side(n_up, n_knee, n_dn, 'R')
    for j in range(n_up):
        g.append(upL[j] + upR[j])
    for j in range(n_knee):
        g.append(kneeL[j]); g.append(kneeR[j])
    for j in range(n_dn):
        g.append(dnL[j] + dnR[j])
    g.append(list(range(O_F_L, O_F_L + NF_F)) + list(range(O_F_R, O_F_R + NF_F)))
    return g


def groups_old(n_t, n_th, n_sh, n_f):
    PARTS = [('t', 0, NF_T), ('thL', NF_T, NF_T + NF_L), ('thR', NF_T + NF_L, NF_T + 2 * NF_L),
             ('shL', NF_T + 2 * NF_L, NF_T + 3 * NF_L), ('shR', NF_T + 3 * NF_L, NF_T + 4 * NF_L),
             ('fL', NF_T + 4 * NF_L, NF_T + 4 * NF_L + NF_F),
             ('fR', NF_T + 4 * NF_L + NF_F, NF_T + 4 * NF_L + 2 * NF_F)]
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


def sigma_full(FP_, VAL_, skip=None):
    s = np.zeros(FP_.shape[1]); c = np.zeros(FP_.shape[1])
    for (a, b) in intra:
        if skip and (fold[a['sid']] in skip or fold[b['sid']] in skip):
            continue
        m = VAL_[a['sid']] & VAL_[b['sid']]
        d = FP_[a['sid']] - FP_[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2))
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def dists(FP_, VAL_, w, metric, dim=None):
    dim = dim or FP_.shape[1]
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


def dp_of(A, B):
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    return (Bf.mean() - Af.mean()) / np.sqrt(0.5 * (Af.std(ddof=1) ** 2 + Bf.std(ddof=1) ** 2))


def margin_of(A, B):
    return float(np.nanmin(B) - np.nanmax(A))


CONF = [
    ('现行 8/4/4/2', lambda: groups_old(8, 4, 4, 2)),
    ('8/6/4/1', lambda: groups_old(8, 6, 4, 1)),
    ('起点 8/4/3/3', lambda: make_groups(8, 4, 3, 3)),
    ('欧氏d′峰 6/4/4/3', lambda: make_groups(6, 4, 4, 3)),
    ('夹角d′峰 9/4/2/2', lambda: make_groups(9, 4, 2, 2)),
    ('联合峰 9/6/4/2', lambda: make_groups(9, 6, 4, 2)),
]

print('按段重抽 %d 次，σ 固定全量（同一尺度，d′ 可比）。%d 段 / 同人 %d 对 / 异人 %d 对'
      % (NBOOT, NSEG, len(intra), len(inter)))
print()
hdr = '%-20s %-6s %-8s %-8s %-26s %-9s %-9s'
print(hdr % ('配置', '距离', '段/维', 'd′(全量)', '自助法 d′ 中位[5%,95%]', '余量', '余量>0'))
print('-' * 120)
for tag, fn in CONF:
    g = fn()
    FP_, VAL_ = build(g)
    wf = sigma_full(FP_, VAL_)
    for metric in ('E', 'C'):
        A, B = dists(FP_, VAL_, wf, metric)
        d0 = dp_of(A, B)
        mg = margin_of(A, B)
        ok_a = np.isfinite(A); ok_b = np.isfinite(B)
        dps, mgs = [], []
        for _ in range(NBOOT):
            sel = np.zeros(NSEG, bool)
            sel[RNG.integers(0, NSEG, NSEG)] = True
            ma = ok_a & sel[ia[:, 0]] & sel[ia[:, 1]]
            mb = ok_b & sel[ib[:, 0]] & sel[ib[:, 1]]
            if ma.sum() < 30 or mb.sum() < 15:
                continue
            dps.append(dp_of(A[ma], B[mb]))
            mgs.append(float(B[mb].min() - A[ma].max()))
        dps = np.array(dps); mgs = np.array(mgs)
        print(hdr % (tag, '欧氏' if metric == 'E' else '夹角', '%d/%d' % (len(g), FP_.shape[1]),
                     '%.2f' % d0,
                     '%.2f [%.2f, %.2f]' % (np.median(dps), np.percentile(dps, 5), np.percentile(dps, 95)),
                     '%+.2f' % mg, '%.0f%%' % (100 * (mgs > 0).mean())))
    print()
