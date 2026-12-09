# -*- coding: utf-8 -*-
"""掩膜 A/B 第三轮：mask 当「帧级质量门」，不做像素级裁剪（2026-12-09）

第二轮结论：
  M3 = 粗段用 M1 + 细段用 M0 ⇒ 与 M0 **数值完全相同**（粗段用 mask 毫无作用）
  M4 = 细段用 M1 + 粗段用 M0 ⇒ 与 M1 相同（漏判 7→3，但误合 0→2）
⇒ mask 的全部作用都在细段，且是「把袖口/裤脚边缘切掉」—— 那既是噪声也是判别信息。

本脚本 M5：mask 只用来**判断这一帧这一段的取色位置是否明显错了**
（人形内像素占比 < THR 就整帧丢弃），颜色本身仍按 M0 全像素均值算。
目标：修掉张华那几帧「弯腰/遮挡导致段位置错」的污染，同时不切掉郭/梁的袖口。

阈值扫 THR = 0.4 / 0.5 / 0.6 / 0.7 / 0.8。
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
THRS = (0.40, 0.50, 0.60, 0.70, 0.80)

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; NA = z['na']; NI = z['ni']; MA = z['ma']; CN = z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D = NS * 2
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


def build_gate(thr, min_frames=10):
    """M5：颜色用全像素均值（M0），但覆盖率 < thr 的帧整帧作废。"""
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    dropped = 0
    for sx in segs:
        ks = sx['ks']
        na = NA[ks]; ni = NI[ks]
        cov = np.where(na > 0, ni / np.maximum(1, na), 1.0)
        keepf = (cov >= thr)
        V = MA[ks].reshape(len(ks), D).astype(np.float32)
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(2, 1).astype(np.float32)
        okk = keepf.repeat(2, 1) & (na.repeat(2, 1) > 0) & (Wc > 0)
        dropped += int((~keepf).sum())
        if okk.sum() == 0 or keepf.sum() < min_frames:
            continue                       # 整段不可用
        FP[sx['sid']] = wmed(np.where(okk, V, 0.0), Wc, okk)
        VAL[sx['sid']] = okk.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL, dropped


def sigma_w(FP, VAL, skip):
    s = np.zeros(D); c = np.zeros(D)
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


def dist(u, v, w, mu_, mv_):
    m = mu_ & mv_ & np.isfinite(u) & np.isfinite(v)
    k = int(m.sum())
    if k < 8:
        return np.nan
    return float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (D / k)))


def run(tag, FP, VAL):
    A = []; B = []; cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(FP, VAL, set(kk))
        d = dist(FP[a['sid']], FP[b['sid']], cache[kk], VAL[a['sid']], VAL[b['sid']])
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    if (~np.isfinite(A)).any() or (~np.isfinite(B)).any():
        print('%s 有 %d 对无法计算' % (tag, int((~np.isfinite(A)).sum() + (~np.isfinite(B)).sum())))
        A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    auc = float((B[:, None] > A[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(2, 60, 900):
        e = ((A > th).mean() + (B <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    th = best[1]
    print('%-26s EER %5.2f%%  AUC %.3f  阈 %6.2f  同人max %6.2f  异人min %6.2f  漏判 %d  误合 %d'
          % (tag, 100 * best[0], auc, th, A.max(), B.min(), int((A > th).sum()), int((B <= th).sum())))


# 基线：不过门
FPg, Vg, dr = build_gate(0.0)
run('M0 基线（无门）', FPg, Vg)
print()
for t in THRS:
    FPg, Vg, dr = build_gate(t)
    nd = int(Vg.all(1).sum())
    run('M5 覆盖率门 >=%.1f（丢 %d 帧·段）' % (t, dr), FPg, Vg)

print('\n（丢帧数 = 该门限下被判「取色位置明显错」的 段-帧 数，总 %d）'
      % int(sum(len(s['ks']) for s in segs) * NS))
