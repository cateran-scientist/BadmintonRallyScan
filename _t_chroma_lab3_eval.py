# -*- coding: utf-8 -*-
"""把亮度 L 加进指纹：能不能救张华？（2026-12-09 23:3x）

背景：68 维 = 34 段 × 只有 (a,b)。诊断显示张华的黑短裤 L≈31、白护膝 L≈176、白鞋 L≈181，
而 a、b 三层几乎重合 —— **亮度这条最强的人眼线索，从来没进过指纹**。

本脚本在 `chroma_lab3_ylp640_256.npz`（同一批帧、同一裁剪，同时存了 M0/M1 两套 L,a,b）上比较：

  M0-ab   34 段 × (a,b)          = 现行基线（§31.4 的 1.39%）
  M0-lab  34 段 × (L,a,b)        = 加亮度
  M1-ab   人形掩膜版 (a,b)
  M1-lab  人形掩膜版 (L,a,b)
  M0-L    只用 L（34 维）        = 亮度单独的判别力
  M0-lab-64 / M1-lab-64          = 再去掉头

评价与 §31.4 完全一致：严格交叉验证（σ 只用两折都不涉及的同人对）+ 段长 ≥20 帧 + 按有效维折算。
只读缓存。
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

HEAD = set(['head0', 'head1'])
KEEP = np.array([nm not in HEAD for nm in NAMES])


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
    FP = np.full((len(segs), D3), np.nan, np.float32)
    VAL = np.zeros((len(segs), D3), bool)
    for sx in segs:
        ks = sx['ks']
        V = field_v[ks].reshape(len(ks), D3).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
        ok = (N >= min_px).repeat(3, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


def sigma_w(FP, VAL, skip):
    DW = FP.shape[1]
    s = np.zeros(DW); c = np.zeros(DW)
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
    for th in np.linspace(2, 80, 1600):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    th = best[1]
    print('%-12s EER %5.2f%%  AUC %.4f  阈 %6.2f  同人max %6.2f  异人min %6.2f  漏判 %2d  误合 %2d'
          % (tag, 100 * best[0], auc, th, Af.max(), Bf.min(), int((A > th).sum()), int((B <= th).sum())))
    if verbose:
        nm = lambda sx: '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
        for i in np.where(A > th)[0]:
            print('    漏判 %s vs %s  %.2f' % (nm(intra[i][0]), nm(intra[i][1]), A[i]))
        for i in np.where(B <= th)[0]:
            print('    误合 %s vs %s  %.2f' % (nm(inter[i][0]), nm(inter[i][1]), B[i]))
    return best[0], th, A, B


def subset(FP, VAL, comps, keep_head=True):
    """comps: 0=L, 1=a, 2=b；返回只含这些分量、只含保留段的视图。"""
    idx = [3 * j + c for j in range(NS) for c in comps if keep_head or NAMES[j] not in HEAD]
    return FP[:, idx], VAL[:, idx], len(idx)


print('段 %d（≥%d 帧）/ 同人对 %d / 异人同场对 %d' % (len(segs), MIN_SEG, len(intra), len(inter)))
print()

FP0, V0 = build(MA3, NA, 1)
FP1, V1 = build(MI3, NI, MIN_IN)

f, v, d = subset(FP0, V0, (1, 2)); run('M0-ab-68', f, v, d)
f, v, d = subset(FP0, V0, (0, 1, 2)); run('M0-lab-102', f, v, d, verbose=True)
f, v, d = subset(FP0, V0, (0,)); run('M0-L-34', f, v, d)
f, v, d = subset(FP1, V1, (1, 2)); run('M1-ab-68', f, v, d)
f, v, d = subset(FP1, V1, (0, 1, 2)); run('M1-lab-102', f, v, d, verbose=True)
print()
f, v, d = subset(FP0, V0, (1, 2), False); run('M0-ab-64(去头)', f, v, d)
f, v, d = subset(FP0, V0, (0, 1, 2), False); run('M0-lab-96(去头)', f, v, d, verbose=True)
f, v, d = subset(FP1, V1, (0, 1, 2), False); run('M1-lab-96(去头)', f, v, d)

# 亮度在各段上的「信号/噪声」比：同人跨段离散 vs 异人离散
print()
print('各分量在白化前的原始尺度（同人对差的中位绝对值）—— 越小说明越稳定：')
for tag, FP, VAL in (('M0', FP0, V0), ('M1', FP1, V1)):
    row = []
    for c, cname in ((0, 'L'), (1, 'a'), (2, 'b')):
        ds = []
        for (a, b) in intra:
            m = VAL[a['sid']] & VAL[b['sid']]
            if not m.any():
                continue
            d = np.abs(FP[a['sid']] - FP[b['sid']])
            sel = np.zeros(D3, bool)
            for j in range(NS):
                sel[3 * j + c] = True
            mm = m & sel
            if mm.any():
                ds.append(np.median(d[mm]))
        row.append('%s %.1f' % (cname, float(np.median(ds))))
    print('  %s  %s' % (tag, '   '.join(row)))
