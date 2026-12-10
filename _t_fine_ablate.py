# -*- coding: utf-8 -*-
"""分段细分定位 + 分布余量（2026-12-10 12:4x）

第一轮结果：5 个分段 × 2 种距离，EER 全 0.00%，只能比「余量」（异人最近 − 同人最远）。
用户提案 6/6/8/3（40 段）余量只有 +0.88（欧氏）/ +4.76（夹角），比现行 8/4/4/2 差。
本脚本做两件事：
  A. 逐项消融 —— 每次只改一处，看是谁把余量吃掉的
  B. 分布余量 —— 除极值外，再报同人 p95 / 异人 p5 之间的空档（极值容易被单个短段绑架）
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

PARTS = [('躯干', 0, NF_T, 't'), ('大腿L', NF_T, NF_T + NF_L, 'th'), ('大腿R', NF_T + NF_L, NF_T + 2 * NF_L, 'th'),
         ('小腿L', NF_T + 2 * NF_L, NF_T + 3 * NF_L, 'sh'), ('小腿R', NF_T + 3 * NF_L, NF_T + 4 * NF_L, 'sh'),
         ('脚L', NF_T + 4 * NF_L, NF_T + 4 * NF_L + NF_F, 'f'),
         ('脚R', NF_T + 4 * NF_L + NF_F, NF_T + 4 * NF_L + 2 * NF_F, 'f')]


def groups_of(n_t, n_thigh, n_shin, n_foot):
    g, names = [], []
    for part, a, b, tag in PARTS:
        k = {'t': n_t, 'th': n_thigh, 'sh': n_shin, 'f': n_foot}[tag]
        n_fine = b - a
        assert n_fine % k == 0, '%s 的 %d 个细带不能等分成 %d' % (part, n_fine, k)
        step = n_fine // k
        for j in range(k):
            g.append(list(range(a + j * step, a + (j + 1) * step)))
            names.append('%s%d' % (part, j))
    return g, names


def build(groups):
    nseg = len(groups)
    FP = np.full((len(segs), nseg * 3), np.nan, np.float32)
    VAL = np.zeros((len(segs), nseg * 3), bool)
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
                out = np.median(v[ok], 0)
                FP[sx['sid'], 3 * gi:3 * gi + 3] = out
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


def eval_split(FP_, VAL_, metric):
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
        if k < max(2, min(8, dim_act)):
            val = np.nan
        elif metric == 'E':
            val = float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim_act / k)))
        else:
            ww = w[m]; uu = u[m]; vv = v[m]
            su = float((uu * uu * ww).sum()); sv = float((vv * vv * ww).sum())
            val = float(np.degrees(np.arccos(np.clip(float((uu * vv * ww).sum()) / np.sqrt(su * sv), -1, 1))))
        (A if a['who'] == b['who'] else B).append(val)
    A = np.array(A); B = np.array(B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    ths = np.linspace(min(Af.min(), Bf.min()), max(Af.max(), Bf.max()), 1600)
    err = np.array([(Af > t).mean() + (Bf <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(e=100 * float(err[k]), th=float(ths[k]),
                amax=float(Af.max()), a95=float(np.percentile(Af, 95)),
                bmin=float(Bf.min()), b05=float(np.percentile(Bf, 5)),
                A=A, B=B, dim=dim_act)


def worst(res, n_pair=3):
    th = res['th']
    bad_i = np.argsort(-np.where(np.isfinite(res['A']), res['A'], -1))[:n_pair]
    bad_j = np.argsort(np.where(np.isfinite(res['B']), res['B'], 9e9))[:n_pair]
    nm = lambda sx: '#%d %s %.2f-%.2f' % (sx['tid'], HN[sx['who']], sx['f0'] / 30.0, sx['f1'] / 30.0)
    out = []
    for i in bad_i:
        a, b = intra[int(i)]
        out.append(('同人最远', nm(a), nm(b), float(res['A'][int(i)])))
    for j in bad_j:
        a, b = inter[int(j)]
        out.append(('异人最近', nm(a), nm(b), float(res['B'][int(j)])))
    return out


ABL = [
    ('8/4/4/2 现行 G28', 8, 4, 4, 2),
    ('6/4/4/2 只少切躯干', 6, 4, 4, 2),
    ('8/6/4/2 只细大腿', 8, 6, 4, 2),
    ('8/4/8/2 只细小腿', 8, 4, 8, 2),
    ('8/4/4/3 只细脚', 8, 4, 4, 3),
    ('6/6/8/3 你的 G40', 6, 6, 8, 3),
    ('8/6/8/3 G42', 8, 6, 8, 3),
    ('12/12/12/6 G60', 12, 12, 12, 6),
]

print('段 %d / 同人对 %d / 异人同场对 %d' % (len(segs), len(intra), len(inter)))
print()
print('%-18s %5s %-38s %-38s' % ('分段', '维', '白化欧氏', '白化夹角'))
print('%-18s %5s %-38s %-38s' % ('', '', 'EER / 余量 / p95-p5 空档', 'EER / 余量 / p95-p5 空档'))
STORE = {}
for tag, nt, nth, nsh, nf in ABL:
    g, names = groups_of(nt, nth, nsh, nf)
    FP_, VAL_ = build(g)
    r1 = eval_split(FP_, VAL_, 'E')
    r2 = eval_split(FP_, VAL_, 'C')
    STORE[tag] = (r1, r2, names)
    print('%-18s %5d  EER %4.2f%%  %+5.2f  %+5.2f        EER %4.2f%%  %+5.2f  %+5.2f'
          % (tag, r1['dim'], r1['e'], r1['bmin'] - r1['amax'], r1['b05'] - r1['a95'],
             r2['e'], r2['bmin'] - r2['amax'], r2['b05'] - r2['a95']))

print()
for tag in ('8/4/4/2 现行 G28', '6/6/8/3 你的 G40'):
    r1, r2, names = STORE[tag]
    print('== %s 的极端对 ==' % tag)
    for metric, res in (('欧氏', r1), ('夹角', r2)):
        print('  [%s] 同人 max %.2f  p95 %.2f | 异人 min %.2f  p5 %.2f | 阈 %.2f'
              % (metric, res['amax'], res['a95'], res['bmin'], res['b05'], res['th']))
        for kind, a, b, d in worst(res):
            print('     %s %-30s vs %-30s %7.2f' % (kind, a, b, d))
