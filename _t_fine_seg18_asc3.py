# -*- coding: utf-8 -*-
"""以 d′（标准判别力）为目标，重做四维坐标爬坡（2026-12-10 14:0x）

此前两种「极大」用余量（异人最近 − 同人最远）定目标，被两对极值绑架，结论不可靠。
改为 d′ = (异人均值 − 同人均值) / sqrt((sd同²+sd异²)/2)，无量纲、用全部 373 对。
一次 build 同时出欧氏 d′ 与夹角 d′，σ 用全量拟合（比按折快，配置间同口径可比）。

三个目标各爬一次：
  e  欧氏 d′ 极大
  c  夹角 d′ 极大
  b  欧氏 d′ + 夹角 d′ 极大（两者兼顾）
每次 ±1 单步、可连续走，直到四邻域无改进。
"""
from itertools import combinations

import sys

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
    g, names = [], []
    for c in chop(NF_T, n_torso):
        g.append(list(c)); names.append('躯干')
    upL, kneeL, dnL = leg_side(n_up, n_knee, n_dn, 'L')
    upR, kneeR, dnR = leg_side(n_up, n_knee, n_dn, 'R')
    for j in range(n_up):
        g.append(upL[j] + upR[j]); names.append('大腿上%d' % j)
    for j in range(n_knee):
        g.append(kneeL[j]); names.append('膝L%d' % j)
        g.append(kneeR[j]); names.append('膝R%d' % j)
    for j in range(n_dn):
        g.append(dnL[j] + dnR[j]); names.append('小腿下%d' % j)
    g.append(list(range(O_F_L, O_F_L + NF_F)) + list(range(O_F_R, O_F_R + NF_F)))
    names.append('双脚')
    return g, names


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


def stats(A, B):
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    mA, sA = float(Af.mean()), float(Af.std(ddof=1))
    mB, sB = float(Bf.mean()), float(Bf.std(ddof=1))
    dp = (mB - mA) / np.sqrt(0.5 * (sA ** 2 + sB ** 2))
    return dict(dp=dp, margin=float(Bf.min() - Af.max()), mA=mA, sA=sA, mB=mB, sB=sB,
                nA=len(Af), nB=len(Bf))


CACHE = {}


def ev(n_t, n_up, n_knee, n_dn, quiet=False):
    k = (n_t, n_up, n_knee, n_dn)
    if k in CACHE:
        return CACHE[k]
    g, names = make_groups(n_t, n_up, n_knee, n_dn)
    FP_, VAL_ = build(g)
    w = sigma_full(FP_, VAL_)
    se = stats(*dists(FP_, VAL_, w, 'E'))
    sc = stats(*dists(FP_, VAL_, w, 'C'))
    r = dict(nseg=len(g), dim=FP_.shape[1], se=se, sc=sc, names=names)
    CACHE[k] = r
    if not quiet:
        print('   探点 躯干%2d/上%2d/膝%d/下%d  %2d段 %3d维  欧氏d′ %.2f  夹角d′ %.2f'
              % (n_t, n_up, n_knee, n_dn, r['nseg'], r['dim'], se['dp'], sc['dp']))
    return r


ORDER = [('n_t', '躯干'), ('n_up', '大腿上'), ('n_knee', '膝每侧'), ('n_dn', '小腿下')]
RANGES = dict(n_t=list(range(5, 13)), n_up=list(range(2, 17)), n_knee=list(range(1, 6)),
              n_dn=list(range(2, 7)))
BASE = dict(n_t=8, n_up=4, n_knee=3, n_dn=3)


def target(r, mode):
    if mode == 'e':
        return r['se']['dp']
    if mode == 'c':
        return r['sc']['dp']
    return r['se']['dp'] + r['sc']['dp']


print('同人 %d 对 / 异人同场 %d 对；目标 = d′（全量 σ）' % (len(intra), len(inter)))
print()


def ascend(mode, start, quiet=False):
    best = dict(start)
    r0 = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], quiet=True)
    path = []
    for it in range(1, 30):
        cur = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], quiet=True)
        moves = []
        for kname, cn in ORDER:
            for d in (+1, -1):
                v = best[kname] + d
                if v not in RANGES[kname]:
                    continue
                cfg = dict(best); cfg[kname] = v
                r = ev(cfg['n_t'], cfg['n_up'], cfg['n_knee'], cfg['n_dn'], quiet=True)
                moves.append((target(r, mode), kname, d, v, r))
        moves.sort(key=lambda x: -x[0])
        gain, kname, d, v, r = moves[0]
        if gain <= target(cur, mode) + 1e-9:
            break
        best[kname] = v
        path.append((kname, d, v))
    rb = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], quiet=True)
    return best, rb, path, r0


if len(sys.argv) > 1 and sys.argv[1] == 'multi':
    STARTS = [
        ('8/4/3/3', dict(n_t=8, n_up=4, n_knee=3, n_dn=3)),
        ('7/7/3/3', dict(n_t=7, n_up=7, n_knee=3, n_dn=3)),
        ('6/4/4/3', dict(n_t=6, n_up=4, n_knee=4, n_dn=3)),
        ('9/5/2/2', dict(n_t=9, n_up=5, n_knee=2, n_dn=2)),
        ('10/3/3/4', dict(n_t=10, n_up=3, n_knee=3, n_dn=4)),
        ('5/6/4/5', dict(n_t=5, n_up=6, n_knee=4, n_dn=5)),
    ]
    for mode, label in (('e', '欧氏 d′'), ('c', '夹角 d′'), ('b', '欧氏+夹角 d′')):
        print('=' * 100)
        print('【%s 极大】六个起点各爬一次' % label)
        print('%-10s %-24s %-8s %-8s %-8s' % ('起点', '终点 躯干/上/膝/下', '段/维', '欧氏d′', '夹角d′'))
        finals = []
        for tag, st in STARTS:
            b, r, path, r0 = ascend(mode, st)
            finals.append((target(r, mode), tag, b, r))
            print('%-10s %-24s %3d/%3d  %8.2f %8.2f'
                  % (tag, '%d/%d/%d/%d/1' % (b['n_t'], b['n_up'], b['n_knee'], b['n_dn']),
                     r['nseg'], r['dim'], r['se']['dp'], r['sc']['dp']))
        finals.sort(key=lambda x: -x[0])
        g, tag, b, r = finals[0]
        print('  ⇒ 全局最好（%s 起）：躯干%d/上%d/膝%d/下%d  %d段 %d维  欧氏 %.2f  夹角 %.2f  合 %.3f'
              % (tag, b['n_t'], b['n_up'], b['n_knee'], b['n_dn'], r['nseg'], r['dim'],
                 r['se']['dp'], r['sc']['dp'], r['se']['dp'] + r['sc']['dp']))
        print()
    sys.exit(0)

RESULT = {}
for mode, label in (('e', '欧氏 d′'), ('c', '夹角 d′'), ('b', '欧氏 + 夹角 d′')):
    print('=' * 100)
    print('【目标：%s 极大】起点 躯干8/上4/膝3/下3' % label)
    best = dict(BASE)
    r0 = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
    print('  起点 欧氏d′ %.2f（余量 %+.2f）/ 夹角d′ %.2f（余量 %+.2f）'
          % (r0['se']['dp'], r0['se']['margin'], r0['sc']['dp'], r0['sc']['margin']))
    for it in range(1, 26):
        cur = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], quiet=True)
        moves = []
        for kname, cn in ORDER:
            for d in (+1, -1):
                v = best[kname] + d
                if v not in RANGES[kname]:
                    continue
                cfg = dict(best); cfg[kname] = v
                r = ev(cfg['n_t'], cfg['n_up'], cfg['n_knee'], cfg['n_dn'], quiet=True)
                moves.append((target(r, mode), kname, d, v, r))
        moves.sort(key=lambda x: -x[0])
        gain, kname, d, v, r = moves[0]
        if gain <= target(cur, mode) + 1e-9:
            print('  第 %2d 轮 无改进，收敛' % it)
            break
        best[kname] = v
        print('  第 %2d 轮 %s %+d → %d   d′ %+.3f（欧氏 %.2f / 夹角 %.2f）'
              % (it, dict(ORDER)[kname], d, v, gain - target(cur, mode), r['se']['dp'], r['sc']['dp']))
    rb = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], quiet=True)
    RESULT[mode] = (dict(best), rb)
    print('  ⇒ 躯干%d / 大腿上%d / 膝每侧%d / 小腿下%d / 双脚1  = %d段 %d维'
          % (best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], rb['nseg'], rb['dim']))
    print('     欧氏 d′ %.2f  余量 %+6.2f | 夹角 d′ %.2f  余量 %+6.2f | 合 %.3f'
          % (rb['se']['dp'], rb['se']['margin'], rb['sc']['dp'], rb['sc']['margin'],
             rb['se']['dp'] + rb['sc']['dp']))
    print()

print('=' * 100)
print('【三个 d′ 极大点】')
print('%-10s %-32s %-8s %-8s %-8s %-8s %-8s' % ('目标', '配置（躯干/上/膝/下/脚）', '段/维', '欧氏d′', '夹角d′', '欧氏余量', '夹角余量'))
for mode in ('e', 'c', 'b'):
    b, r = RESULT[mode]
    print('%-10s %-32s %3d/%3d  %8.2f %8.2f %+8.2f %+8.2f'
          % (mode, '%d/%d/%d/%d/1' % (b['n_t'], b['n_up'], b['n_knee'], b['n_dn']),
             r['nseg'], r['dim'], r['se']['dp'], r['sc']['dp'], r['se']['margin'], r['sc']['margin']))
print()
for mode in ('e', 'c', 'b'):
    b, r = RESULT[mode]
    print('%s 构成（%d 段）：%s' % (mode, r['nseg'], ' '.join(r['names'])))
