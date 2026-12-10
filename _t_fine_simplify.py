# -*- coding: utf-8 -*-
"""简化方案：双脚合并 / 腿三段（大腿上部 · 膝盖 · 小腿下部）/ 大腿上部与小腿下部各自左右合并
（2026-12-10 12:4x）

膝盖段的上下边界不是等分，而是由护膝实物位置定（`_t_knee_probe.py`）：
  张华（白护膝）L 平台 u≈0.33–0.69，郭（深护膝）u≈0.36–0.66，膝点 u=0.5。
  取 u∈[1/3, 2/3] 作为膝盖段：大腿末端 1/3 + 小腿首端 1/3。
  ⇒ 大腿 24 细带里取 j=16..23（8 带，t 0.667–1.0）；小腿取 j=0..7（8 带，s 0–0.333）。

对照口径：
  A  8/4/4/2 现行（28 段 84 维）
  B  8/6/4/1（30 段 90 维，§31.13 最佳）
  C  新方案 13 段 39 维：躯干8 + 大腿上部(左右合并) + 膝L + 膝R + 小腿下部(左右合并) + 双脚合并
  D  同上但膝盖也左右合并（12 段 36 维）
  E  同上但双脚不合并（14 段 42 维）
  F  膝盖段放宽到 9 带（大腿 j=15..23 + 小腿 j=0..8，共 18 带）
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
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def rng_(o, a, b):
    return list(range(o + a, o + b))


def groups_of(n_t, n_thigh, n_shin, n_foot):
    """与 _t_fine_eval.py 完全相同的分段定义（大腿/小腿都是整条等分，不挖膝盖）"""
    parts = [('躯干', 0, NF_T), ('大腿L', O_TH_L, O_TH_L + NF_L), ('大腿R', O_TH_R, O_TH_R + NF_L),
             ('小腿L', O_SH_L, O_SH_L + NF_L), ('小腿R', O_SH_R, O_SH_R + NF_L),
             ('脚L', O_F_L, O_F_L + NF_F), ('脚R', O_F_R, O_F_R + NF_F)]
    g, names = [], []
    for part, a, b in parts:
        k = n_t if part == '躯干' else (n_thigh if part.startswith('大腿') else
                                       (n_shin if part.startswith('小腿') else n_foot))
        step = (b - a) // k
        for j in range(k):
            g.append(list(range(a + j * step, a + (j + 1) * step)))
            names.append('%s%d' % (part, j))
    return g, names


def make_groups(knee_lo=16, knee_hi=8, merge_side=True, merge_knee=False, merge_feet=True,
                knee_mode='split'):
    """knee_mode: split = 大腿末端 + 小腿首端（跨关节，护膝实际位置）
                   up    = 只取大腿末端 1/3（膝不跨关节）
                   dn    = 只取小腿首端 1/3"""
    g, names = [], []
    for j in range(8):
        g.append(rng_(0, j * (NF_T // 8), (j + 1) * (NF_T // 8)))
        names.append('躯干%d' % j)
    if knee_mode == 'split':
        upT, kneeT = rng_(O_TH_L, 0, knee_lo), rng_(O_TH_L, knee_lo, NF_L)
        dnS, kneeS = rng_(O_SH_L, knee_hi, NF_L), rng_(O_SH_L, 0, knee_hi)
    elif knee_mode == 'up':
        upT, kneeT = rng_(O_TH_L, 0, knee_lo), rng_(O_TH_L, knee_lo, NF_L)
        dnS, kneeS = rng_(O_SH_L, 0, NF_L), []
    else:
        upT, kneeT = rng_(O_TH_L, 0, NF_L), []
        dnS, kneeS = rng_(O_SH_L, knee_hi, NF_L), rng_(O_SH_L, 0, knee_hi)
    kneeL = kneeT + kneeS
    kneeR = [i + NF_L for i in kneeT] + [i + NF_L for i in kneeS]
    upL, upR = upT, [i + NF_L for i in upT]
    dnL, dnR = dnS, [i + NF_L for i in dnS]
    feet = rng_(O_F_L, 0, NF_F) + (rng_(O_F_R, 0, NF_F) if merge_feet else [])
    if merge_side:
        g.append(upL + upR); names.append('大腿上部')
        if merge_knee:
            g.append(kneeL + kneeR); names.append('膝盖')
        else:
            g.append(kneeL); names.append('膝L')
            g.append(kneeR); names.append('膝R')
        g.append(dnL + dnR); names.append('小腿下部')
    else:
        g.append(upL); names.append('大腿上L')
        g.append(upR); names.append('大腿上R')
        g.append(kneeL); names.append('膝L')
        g.append(kneeR); names.append('膝R')
        g.append(dnL); names.append('小腿下L')
        g.append(dnR); names.append('小腿下R')
    g.append(feet); names.append('双脚')
    if not merge_feet:
        g[-1] = rng_(O_F_L, 0, NF_F); names[-1] = '脚L'
        g.append(rng_(O_F_R, 0, NF_F)); names.append('脚R')
    return g, names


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


def eer_of(A, B):
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    auc = float((Bf[:, None] > Af[None, :]).mean() + 0.5 * (Bf[:, None] == Af[None, :]).mean())
    lo, hi = min(Af.min(), Bf.min()), max(Af.max(), Bf.max())
    ths = np.linspace(lo, hi, 1600)
    err = np.array([(Af > t).mean() + (Bf <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(e=100 * float(err[k]), th=float(ths[k]), auc=auc,
                amax=float(Af.max()), bmin=float(Bf.min()), A=Af, B=Bf,
                nA=int(len(Af)), nB=int(len(Bf)))


CUR = {}


def run(tag, FP_, VAL_, metric='euclid', verbose=False):
    dim_act = FP_.shape[1]
    A, B = [], []
    cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(FP_, VAL_, set(kk))
        w = cache[kk]
        u, v = FP_[a['sid']], FP_[b['sid']]
        m = VAL_[a['sid']] & VAL_[b['sid']] & np.isfinite(u) & np.isfinite(v)
        k = int(m.sum())
        need = max(2, min(8, dim_act))
        if k < need:
            val = np.nan
        elif metric == 'euclid':
            val = float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim_act / k)))
        else:
            ww = w[m]; uu = u[m]; vv = v[m]
            su = float((uu * uu * ww).sum()); sv = float((vv * vv * ww).sum())
            if su < 1e-12 or sv < 1e-12:
                val = np.nan
            else:
                c = float((uu * vv * ww).sum()) / np.sqrt(su * sv)
                val = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        (A if a['who'] == b['who'] else B).append(val)
    A = np.array(A); B = np.array(B)
    m = eer_of(A, B)
    print('%-34s %3d维  EER %5.2f%%  阈 %6.2f  同人max %6.2f  异人min %6.2f  余量 %+6.2f  漏 %2d  误合 %2d'
          % (tag, dim_act, m['e'], m['th'], m['amax'], m['bmin'], m['bmin'] - m['amax'],
             int((m['A'] > m['th']).sum()), int((m['B'] <= m['th']).sum())))
    if verbose:
        nm = lambda sx: '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
        for i in np.where(A > m['th'])[0]:
            print('      漏判 %s vs %s  %.2f' % (nm(intra[i][0]), nm(intra[i][1]), A[i]))
        for i in np.where(B <= m['th'])[0]:
            print('      误合 %s vs %s  %.2f' % (nm(inter[i][0]), nm(inter[i][1]), B[i]))
    CUR[tag] = (m['e'], m['th'], A, B, m['bmin'] - m['amax'])
    return m


print('段 %d / 同人对 %d / 异人同场对 %d' % (len(segs), len(intra), len(inter)))
print()

CONF = [
    ('A0 现行 8/4/4/2', groups_of(8, 4, 4, 2)),
    ('B0 8/6/4/1', groups_of(8, 6, 4, 1)),
    ('C 新方案 13 段', make_groups(knee_lo=16, knee_hi=8)),
    ('D 膝也合并 12 段', make_groups(knee_lo=16, knee_hi=8, merge_knee=True)),
    ('E 双脚不合 14 段', make_groups(knee_lo=16, knee_hi=8, merge_feet=False)),
    ('F 膝放宽 9 带', make_groups(knee_lo=15, knee_hi=9)),
    ('G 腿三段·左右不合·脚不合 16 段', make_groups(knee_lo=16, knee_hi=8, merge_side=False, merge_feet=False)),
    ('H 膝只在大腿末端', make_groups(knee_mode='up')),
    ('I 膝只在小腿首端', make_groups(knee_mode='dn')),
]
for tag, (g, names) in CONF:
    print('【白化欧氏】 %s' % tag)
    FP_, VAL_ = build(g)
    run(tag + ' | 欧氏', FP_, VAL_, 'euclid', verbose=tag.startswith('C'))
    print('      ↳ %s' % ' '.join(names))
print()
for tag, (g, names) in CONF:
    FP_, VAL_ = build(g)
    run(tag + ' | 夹角', FP_, VAL_, 'cos')
print()
print('【汇总】')
print('%-24s %-30s %-30s' % ('口径', '白化欧氏', '白化夹角'))
for tag, _ in CONF:
    e1 = CUR[tag + ' | 欧氏']; e2 = CUR[tag + ' | 夹角']
    print('%-24s EER %5.2f%%  余量 %+6.2f   EER %5.2f%%  余量 %+6.2f'
          % (tag, e1[0], e1[4], e2[0], e2[4]))
