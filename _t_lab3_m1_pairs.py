# -*- coding: utf-8 -*-
"""M1 多错的那 2 对是谁、为什么（2026-12-10 01:0x）

用户 00:5x：「你没有任何解释说明为啥 M1 会差」。
上一版解释（削掉亮度差最大的那圈）量级上不成立（环 1.5 px、色差 ≤1.5），撤回。
本脚本给两件事：
  ① 每段在 M1 下还剩多少有效帧（M1 丢帧 ⇒ 中位数更抖）
  ② M1 新多出来的那几对具体是哪两段、哪一段的颜色/距离变了多少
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

z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA3, MI3, CN = z['meta'], z['na'], z['ni'], z['ma3'], z['mi3'], z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D3 = NS * 3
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
HEAD = ('head0', 'head1')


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


def build(fv, fn, min_px):
    FP = np.full((len(segs), D3), np.nan, np.float32)
    VAL = np.zeros((len(segs), D3), bool)
    NV = np.zeros((len(segs), NS), np.int32)
    V3 = MA3.reshape(len(MA3), NS, 3) if fv is MA3 else MI3.reshape(len(MI3), NS, 3)
    for sx in segs:
        ks = sx['ks']
        V = V3[ks].reshape(len(ks), D3).astype(np.float32)
        N = fn[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
        ok = (N >= min_px).repeat(3, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
        NV[sx['sid']] = ((N >= min_px) & (CN[ks] > 0)).sum(0)
    return FP, VAL, NV


def sigma_w(FP, VAL, skip):
    s = np.zeros(FP.shape[1]); c = np.zeros(FP.shape[1])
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


KEEP = np.array([nm not in HEAD for nm in NAMES])
KN = [nm for nm in NAMES if nm not in HEAD]
KA = np.array([3 * j + c for j in range(NS) if NAMES[j] not in HEAD for c in range(3)])


def dists(FP, VAL):
    f = FP[:, KA]; v = VAL[:, KA]
    A = np.full(len(intra), np.nan); B = np.full(len(inter), np.nan)
    cache = {}
    for arr, lst in ((A, intra), (B, inter)):
        for i, (a, b) in enumerate(lst):
            kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
            if kk not in cache:
                cache[kk] = sigma_w(f, v, set(kk))
            w = cache[kk]
            u, ww = f[a['sid']], f[b['sid']]
            m = v[a['sid']] & v[b['sid']] & np.isfinite(u) & np.isfinite(ww)
            k = int(m.sum())
            if k >= 8:
                arr[i] = float(np.sqrt((((u[m] - ww[m]) ** 2) * w[m]).sum() * (len(KA) / k)))
    return A, B


def eer(A, B, grid=1600):
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    best = (9.0, 0.0)
    for th in np.linspace(2, 60, grid):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    return best[0], best[1]


FP0, V0, NV0 = build(MA3, NA, 1)
FP1, V1, NV1 = build(MI3, NI, MIN_IN)
A0, B0 = dists(FP0, V0); A1, B1 = dists(FP1, V1)
e0, th0 = eer(A0, B0); e1, th1 = eer(A1, B1)
nm = lambda sx: '#%d(%s %d-%d, %d帧)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'], len(sx['ks']))
print('M0-lab EER %.2f%% 阈 %.2f;M1-lab EER %.2f%% 阈 %.2f' % (100 * e0, th0, 100 * e1, th1))
print()
print('=' * 100)
print('① 每段有效帧：M0 有 vs M1 有（M1 丢帧 ⇒ 加权中位数样本更少）')
print('=' * 100)
tot0 = 0; tot1 = 0
lost = []
for sx in segs:
    s = sx['sid']
    n0 = int((NA[sx['ks']] > 0).any(1).sum())
    n1 = int((NI[sx['ks']] >= MIN_IN).any(1).sum())
    tot0 += n0; tot1 += n1
    if n0 > 0 and n1 < n0:
        lost.append((n0 - n1, n0, n1, sx))
lost.sort(key=lambda x: -x[3] if False else -x[0])
print('全部段、全部段名累计：M0 %d 个"段-帧"有数据，M1 %d，丢 %d（%.1f%%）'
      % (tot0, tot1, tot0 - tot1, 100.0 * (tot0 - tot1) / max(1, tot0)))
print('丢得最多的 8 个段：')
for d, n0, n1, sx in lost[:8]:
    print('   %-34s 帧 %d→%d（丢 %d，%.0f%%）' % (nm(sx), n0, n1, d, 100.0 * d / max(1, n0)))
print()
print('=' * 100)
print('② M1 新多错的同人对（M0 判对、M1 判错）')
print('=' * 100)
new = [i for i in range(len(intra)) if np.isfinite(A0[i]) and np.isfinite(A1[i]) and A0[i] <= th0 and A1[i] > th1]
old = [i for i in range(len(intra)) if np.isfinite(A0[i]) and np.isfinite(A1[i]) and A0[i] > th0]
print('M0 错 %d 对；M1 错 %d 对；M1 新多错 %d 对' % (len(old), int((A1[np.isfinite(A1)] > th1).sum()), len(new)))
for i in new:
    a, b = intra[i]
    print('   %s  vs  %s' % (nm(a), nm(b)))
    print('       距离 M0 %.2f（阈 %.2f）→ M1 %.2f（阈 %.2f）' % (A0[i], th0, A1[i], th1))
    # 哪一段变化最大（同段两版颜色差）
    d0 = np.abs(FP0[a['sid']] - FP0[b['sid']])[KA]
    d1 = np.abs(FP1[a['sid']] - FP1[b['sid']])[KA]
    segname = [KN[k // 3] for k in range(len(KA))]
    comp = ['L', 'a', 'b']
    dd = np.abs(np.nan_to_num(d1) - np.nan_to_num(d0))
    top = np.argsort(-dd)[:5]
    for k in top:
        print('       %-8s(%s) 同人差 M0 %.2f → M1 %.2f（变 %.2f）'
              % (segname[k], comp[k % 3], d0[k], d1[k], d1[k] - d0[k]))
    # 有效帧
    for sx in (a, b):
        s = sx['sid']
        print('       %-30s 有效帧 M0 %4d → M1 %4d' % (nm(sx), int((NA[sx['ks']] > 0).any(1).sum()),
                                                   int((NI[sx['ks']] >= MIN_IN).any(1).sum())))
