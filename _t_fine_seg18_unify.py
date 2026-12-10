# -*- coding: utf-8 -*-
"""把「余量」换算成可跨距离定义比较的无量纲分数（2026-12-10 14:0x）

问题：余量（异人最近 − 同人最远）在欧氏下单位是白化色差、在夹角下单位是度，
      7.76 与 13.86 不可比。
做法（都用全量 σ，单一尺度）：
  d′  = (异人均值 − 同人均值) / sqrt((sd_同² + sd_异²)/2)      ← 标准效应量，无量纲
  标准化余量 = (异人最近 − 同人最远) / sd_同                    ← 余量相当于几个同人标准差
  相对余量   = (异人最近 − 同人最远) / 同人均值                  ← 阈值可活动区间占同人均值的百分比
d′ 是文献里的标准判别力指标（两个分布中心距除以合并标准差），与距离单位无关，
所以「欧氏的 d′」和「夹角的 d′」可以放在同一列里比大小。
注意 d′ 用的是均值，比余量（只看两个极值）稳；余量仍是「阈值能不能标得动」的直接度量。
"""
from itertools import combinations

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5
MIN_PX = 8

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
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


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


def sigma_full(FP_, VAL_):
    s = np.zeros(FP_.shape[1]); c = np.zeros(FP_.shape[1])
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


CONF = [
    ('现行 8/4/4/2', lambda: groups_old(8, 4, 4, 2)),
    ('8/6/4/1 上轮最佳', lambda: groups_old(8, 6, 4, 1)),
    ('新 起点 8/4/3/3', lambda: make_groups(8, 4, 3, 3)),
    ('新 欧氏极大 8/7/3/5', lambda: make_groups(8, 7, 3, 5)),
    ('新 折中 8/7/3/3', lambda: make_groups(8, 7, 3, 3)),
    ('新 夹角极大 7/14/3/2', lambda: make_groups(7, 14, 3, 2)),
]

print('统一分数：d′ = (异人均值 − 同人均值)/sqrt((sd同²+sd异²)/2)；标准化余量 = 余量/sd同；相对余量 = 余量/同人均值')
print('两者都无量纲，可跨距离定义（色差 / 度）比较。同人 %d 对、异人同场 %d 对。' % (len(intra), len(inter)))
print()
hdr = '%-22s %-4s %-6s %-22s %-22s %-8s %-8s %-8s %-8s'
print(hdr % ('配置', '距离', '段/维', '同人 均值±sd', '异人 均值±sd', '余量', 'd′', '标准化余量', '相对余量'))
print('-' * 130)
ROWS = []
for tag, fn in CONF:
    g = fn()
    FP_, VAL_ = build(g)
    w = sigma_full(FP_, VAL_)
    for metric, (A, B), mn in (('欧氏', dists(FP_, VAL_, w, 'E'), 'E'),
                               ('夹角', dists(FP_, VAL_, w, 'C'), 'C')):
        Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
        mA, sA = float(Af.mean()), float(Af.std(ddof=1))
        mB, sB = float(Bf.mean()), float(Bf.std(ddof=1))
        margin = float(Bf.min() - Af.max())
        dprime = (mB - mA) / np.sqrt(0.5 * (sA ** 2 + sB ** 2))
        print(hdr % (tag, metric, '%d/%d' % (len(g), FP_.shape[1]),
                     '%.2f ± %.2f' % (mA, sA), '%.2f ± %.2f' % (mB, sB),
                     '%+.2f' % margin, '%.2f' % dprime, '%.2f' % (margin / sA),
                     '%5.1f%%' % (100 * margin / mA)))
        ROWS.append((tag, metric, len(g), FP_.shape[1], mA, sA, mB, sB, margin, dprime,
                     margin / sA, margin / mA))
print()
print('【按 d′ 排序（越大判别力越强，可跨距离比）】')
for r in sorted(ROWS, key=lambda x: -x[9]):
    print('  %-22s %-4s %d段 %3d维   d′ %.2f   标准化余量 %.2f   相对余量 %5.1f%%'
          % (r[0], r[1], r[2], r[3], r[9], r[10], 100 * r[11]))
