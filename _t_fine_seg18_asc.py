# -*- coding: utf-8 -*-
"""四维（躯干 / 大腿上 / 膝 / 小腿下）坐标扫描：各维度 ±1 看单调性，再爬坡找极大（2026-12-10 13:4x）

起点 = 用户口径 + 躯干 8：躯干8 / 大腿上4 / 膝各3 / 小腿下3 / 双脚合并1（22 段 66 维）。
固定不动的两条已验证：左右合并、双脚合并（不合都更差）。

指标两条都看：
  白化欧氏余量（生产口径，余量 = 异人最近 − 同人最远）
  白化夹角余量（上轮在 8/6/4/1 上更稳，10.87）
选点用「欧氏 + 夹角」两者之和（此前 8/6/3/3 两指标同向，无冲突）。

一维曲线：只改一个维度、其余钉在起点，扫 ±1 及更宽范围看单调性；
坐标上升：每轮取各维最优点更新起点，最多 3 轮或不再变好为止（吃掉维度间交互）。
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
        g.append(list(c)); names.append('躯干%d' % len(names))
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
    s = np.zeros(FP_.shape[1]); c = np.zeros(FP_.shape[1])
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
    lo, hi = min(Af.min(), Bf.min()), max(Af.max(), Bf.max())
    ths = np.linspace(lo, hi, 1600)
    err = np.array([(Af > t).mean() + (Bf <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(e=100 * float(err[k]), th=float(ths[k]),
                amax=float(Af.max()), bmin=float(Bf.min()), A=Af, B=Bf)


def metrics(FP_, VAL_, metric='euclid'):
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
    m['margin'] = m['bmin'] - m['amax']
    m['miss'] = int((m['A'] > m['th']).sum())
    m['false'] = int((m['B'] <= m['th']).sum())
    return m


CACHE = {}


def ev(n_t, n_up, n_knee, n_dn):
    k = (n_t, n_up, n_knee, n_dn)
    if k in CACHE:
        return CACHE[k]
    g, _ = make_groups(n_t, n_up, n_knee, n_dn)
    FP_, VAL_ = build(g)
    m1 = metrics(FP_, VAL_, 'euclid')
    m2 = metrics(FP_, VAL_, 'cos')
    r = dict(nseg=len(g), dim=FP_.shape[1], e=m1, c=m2,
             score=m1['margin'] + m2['margin'])
    CACHE[k] = r
    print('  · 扫描点 躯干%2d/大腿上%d/膝%d/小腿下%d → %2d段 %3d维  欧氏 %+6.2f  夹角 %+6.2f  合 %+6.2f'
          % (n_t, n_up, n_knee, n_dn, r['nseg'], r['dim'], m1['margin'], m2['margin'], r['score']))
    return r


NAMES = [('n_t', '躯干'), ('n_up', '大腿上'), ('n_knee', '膝(每侧)'), ('n_dn', '小腿下')]
RANGES = dict(n_t=list(range(5, 13)), n_up=list(range(2, 17)), n_knee=list(range(1, 6)),
              n_dn=list(range(2, 7)))

base = dict(n_t=8, n_up=4, n_knee=3, n_dn=3)
print('段 %d / 同人对 %d / 异人同场对 %d' % (len(segs), len(intra), len(inter)))

import sys
if len(sys.argv) > 1 and sys.argv[1] == 'pick':
    print()
    print('%-24s %-6s %-8s %-9s %-9s %-8s %-8s' % ('口径', '段/维', '欧氏余量', '夹角余量', '合', '欧氏漏/误', '夹角漏/误'))
    PICK = [(8, 4, 3, 3), (8, 6, 2, 3), (8, 6, 3, 3), (8, 7, 2, 3), (8, 7, 3, 3),
            (8, 7, 4, 3), (8, 8, 2, 3), (8, 7, 2, 4), (8, 7, 3, 4)]
    for cfg in PICK:
        r = ev(*cfg)
        print('%-24s %3d/%3d %+8.2f  %+8.2f  %+8.2f  %d/%d      %d/%d'
              % ('躯干%d/上%d/膝%d/下%d' % cfg, r['nseg'], r['dim'], r['e']['margin'], r['c']['margin'],
                 r['score'], r['e']['miss'], r['e']['false'], r['c']['miss'], r['c']['false']))
    sys.exit(0)
if len(sys.argv) > 1 and sys.argv[1] in ('e', 'c'):
    KEY = sys.argv[1]
    KN = '欧氏' if KEY == 'e' else '夹角'
    ORDER = ['n_t', 'n_up', 'n_knee', 'n_dn']
    CN = dict(NAMES)

    def sc(r):
        return r['e']['margin'] if KEY == 'e' else r['c']['margin']

    def show(b, r):
        print('  → 躯干%d/大腿上%d/膝%d/小腿下%d  %d段 %d维  %s余量 %+6.2f  （欧氏 %+6.2f / 夹角 %+6.2f）'
              % (b['n_t'], b['n_up'], b['n_knee'], b['n_dn'], r['nseg'], r['dim'],
                 KN, sc(r), r['e']['margin'], r['c']['margin']))

    print()
    print('=' * 104)
    print('【只按%s余量爬坡】起点 躯干8/大腿上4/膝3/小腿下3' % KN)
    best = dict(base)
    r0 = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
    show(best, r0)
    for it in range(1, 25):
        cur = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
        moves = []
        for kname in ORDER:
            for d in (+1, -1):
                v = best[kname] + d
                if v not in RANGES[kname]:
                    continue
                cfg = dict(best); cfg[kname] = v
                r = ev(cfg['n_t'], cfg['n_up'], cfg['n_knee'], cfg['n_dn'])
                moves.append((sc(r), kname, d, v, r))
        moves.sort(key=lambda x: -x[0])
        gain, kname, d, v, r = moves[0]
        if gain <= sc(cur) + 1e-9:
            print('第 %2d 轮  无改进，收敛' % it)
            break
        best[kname] = v
        print('第 %2d 轮  %s %+d → %d   +%.2f（%s余量 %+6.2f）'
              % (it, CN[kname], d, v, gain - sc(cur), KN, gain))
    rb = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
    print()
    print('【%s极大】躯干%d / 大腿上%d / 膝每侧%d / 小腿下%d / 双脚1  ⇒ %d段 %d维'
          % (KN, best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], rb['nseg'], rb['dim']))
    print('   %s EER %4.2f%%  余量 %+6.2f  漏%d 误%d'
          % (KN, (rb['e'] if KEY == 'e' else rb['c'])['e'], sc(rb),
             (rb['e'] if KEY == 'e' else rb['c'])['miss'], (rb['e'] if KEY == 'e' else rb['c'])['false']))
    print('   另一指标参考：欧氏 %+6.2f / 夹角 %+6.2f' % (rb['e']['margin'], rb['c']['margin']))
    g, names = make_groups(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
    print('   构成：%s' % ' '.join(names))
    sys.exit(0)

print('起点 躯干8/大腿上4/膝3/小腿下3（用户口径 + 躯干 8）')
print()

print('=' * 108)
print('【一维曲线】只改一个维度，其余钉在起点')
print('%-8s %-5s %-7s %-8s %-8s %-8s %-8s' % ('维度', '取值', '段/维', '欧氏余量', '夹角余量', '欧氏EER', '夹角EER'))
CURVES = {}
for kname, cn in NAMES:
    print('-' * 108)
    rows = []
    for v in RANGES[kname]:
        cfg = dict(base); cfg[kname] = v
        r = ev(cfg['n_t'], cfg['n_up'], cfg['n_knee'], cfg['n_dn'])
        rows.append((v, r))
        star = ' ←起点' if v == base[kname] else ''
        print('%-8s %-5d %3d/%3d  %+8.2f  %+8.2f  %7.2f%%  %7.2f%%%s'
              % (cn, v, r['nseg'], r['dim'], r['e']['margin'], r['c']['margin'],
                 r['e']['e'], r['c']['e'], star))
    CURVES[kname] = rows

print()
print('=' * 108)
print('【坐标上升】每轮各维 ±1 试步，取最好的一步并接受（可连续走）')
best = dict(base)
r0 = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
print('第 0 轮  躯干%d/大腿上%d/膝%d/小腿下%d  合 %+6.2f' % (
    best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], r0['score']))
trace = [(dict(best), r0)]
for it in range(1, 9):
    cur = ev(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
    moves = []
    for kname, cn in NAMES:
        for d in (+1, -1):
            v = best[kname] + d
            if v not in RANGES[kname]:
                continue
            cfg = dict(best); cfg[kname] = v
            r = ev(cfg['n_t'], cfg['n_up'], cfg['n_knee'], cfg['n_dn'])
            moves.append((r['score'], kname, d, v, r))
    moves.sort(key=lambda x: -x[0])
    gain, kname, d, v, r = moves[0]
    if gain <= cur['score'] + 1e-9:
        print('第 %d 轮  无改进（当前合 %+6.2f 已是这四点邻域内的极大）' % (it, cur['score']))
        break
    best[kname] = v
    print('第 %d 轮  %s %+d → %d   合 %+6.2f（+%.2f）' % (it, dict(NAMES)[kname], d, v, r['score'], gain - cur['score']))
    trace.append((dict(best), r))

print()
print('=' * 108)
print('【汇总】极大点 vs 起点 vs 上轮最佳')
g, names = make_groups(best['n_t'], best['n_up'], best['n_knee'], best['n_dn'])
FP_, VAL_ = build(g)
mb1, mb2 = metrics(FP_, VAL_, 'euclid'), metrics(FP_, VAL_, 'cos')
print('极大点  躯干%d/大腿上%d/膝%d/小腿下%d  %d段 %d维  欧氏EER %4.2f%% 余量 %+6.2f 漏%d 误%d | 夹角EER %4.2f%% 余量 %+6.2f 漏%d 误%d'
      % (best['n_t'], best['n_up'], best['n_knee'], best['n_dn'], len(g), FP_.shape[1],
         mb1['e'], mb1['margin'], mb1['miss'], mb1['false'],
         mb2['e'], mb2['margin'], mb2['miss'], mb2['false']))
print('        ↳ %s' % ' '.join(names))
print('起点    躯干8/大腿上4/膝3/小腿下3  欧氏余量 %+6.2f  夹角余量 %+6.2f'
      % (r0['e']['margin'], r0['c']['margin']))
import json
json.dump({'best': best, 'segs': [(int(s['tid']), int(s['who']), int(s['f0']), int(s['f1'])) for s in segs]},
          open(P.out('seg18_asc.json'), 'w'), ensure_ascii=False)
print('（结果存 %s）' % P.out('seg18_asc.json'))
