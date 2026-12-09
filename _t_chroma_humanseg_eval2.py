# -*- coding: utf-8 -*-
"""掩膜 A/B 第二轮：按部位选择性使用人形 mask（2026-12-09，只读缓存）

第一轮结论（`_t_chroma_humanseg_eval.py`）：
  M0 骨架圆盘 EER 1.39%、同人漏判 7 对（全张华）、异人误合 0
  M1 全段硬交集 EER 1.47%、同人漏判 3 对（全张华）、**异人误合 2 对（郭/梁）**
⇒ 假设：mask 对「粗段」（躯干/大腿/上臂）是净收益，对「细段」（前臂/小腿/头/脚）
   是净损失 —— 细段宽 20~30 px，而 mask 在 256 分辨率下的边界误差 2~3 px，
   切掉的是袖口/裤脚这类**判别性最强**的像素。

本脚本：混合口径 M3 = 粗段用 M1（人形内）、细段用 M0（骨架原样），并做粗/细两组的
组内 A/B，检验上述假设。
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

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; NA = z['na']; NI = z['ni']; MA = z['ma']; MI = z['mi']; CN = z['cn']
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

COARSE = set(['torso%d' % j for j in range(4)])
for base in ('thigh', 'uarm'):
    for side in ('L', 'R'):
        for j in range(3):
            COARSE.add('%s%s%d' % (base, side, j))
FINE = [nm for nm in NAMES if nm not in COARSE]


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
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        V = field_v[ks].reshape(len(ks), D).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(2, 1).astype(np.float32)
        ok = (N >= min_px).repeat(2, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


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
        return np.nan, k
    return float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (D / k))), k


def run(tag, FP, VAL, verbose=False):
    A = []; B = []; cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(FP, VAL, set(kk))
        d, _ = dist(FP[a['sid']], FP[b['sid']], cache[kk], VAL[a['sid']], VAL[b['sid']])
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    ok = np.isfinite(A) & np.isfinite(B) if False else None
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    auc = float((Bf[:, None] > Af[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(2, 60, 900):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    th = best[1]
    na_ = int((A > th).sum()); nb_ = int((B <= th).sum())
    print('%-30s EER %5.2f%%  AUC %.3f  阈 %6.2f  同人max %6.2f  异人min %6.2f  漏判 %d  误合 %d'
          % (tag, 100 * best[0], auc, th, Af.max(), Bf.min(), na_, nb_))
    if verbose:
        print('    漏判：' + '; '.join('#%d(%s %d-%d)vs#%d(%s %d-%d)'
                                    % (intra[i][0]['tid'], HN[intra[i][0]['who']], intra[i][0]['f0'], intra[i][0]['f1'],
                                       intra[i][1]['tid'], HN[intra[i][1]['who']], intra[i][1]['f0'], intra[i][1]['f1'])
                                    for i in np.where(A > th)[0]))
        print('    误合：' + '; '.join('#%d(%s %d-%d)vs#%d(%s %d-%d)'
                                    % (inter[i][0]['tid'], HN[inter[i][0]['who']], inter[i][0]['f0'], inter[i][0]['f1'],
                                       inter[i][1]['tid'], HN[inter[i][1]['who']], inter[i][1]['f0'], inter[i][1]['f1'])
                                    for i in np.where(B <= th)[0]))
    return best, A, B


FP0, V0 = build(MA, NA, 1)
FP1, V1 = build(MI, NI, MIN_IN)

print('粗段 %d（躯干4 + 上臂6 + 大腿6）/ 细段 %d（前臂6 + 小腿6 + 头2 + 脚4）'
      % (len(COARSE), len(FINE)))
print()
run('M0 全段骨架圆盘', FP0, V0, verbose=True)
run('M1 全段硬交集', FP1, V1, verbose=True)
print()

# M3：粗段用 M1、细段用 M0
FP3 = FP0.copy(); V3 = V0.copy()
for j, nm in enumerate(NAMES):
    if nm in COARSE:
        FP3[:, 2 * j:2 * j + 2] = FP1[:, 2 * j:2 * j + 2]
        V3[:, 2 * j:2 * j + 2] = V1[:, 2 * j:2 * j + 2]
run('M3 粗段M1 + 细段M0（假设）', FP3, V3, verbose=True)

# M4：反过来（细段 M1、粗段 M0），作对照
FP4 = FP0.copy(); V4 = V0.copy()
for j, nm in enumerate(NAMES):
    if nm in FINE:
        FP4[:, 2 * j:2 * j + 2] = FP1[:, 2 * j:2 * j + 2]
        V4[:, 2 * j:2 * j + 2] = V1[:, 2 * j:2 * j + 2]
run('M4 细段M1 + 粗段M0（对照）', FP4, V4)

# 只用粗段（16 维→32 维）看张华问题是否只在细段
for tag, keep in (('只粗段', COARSE), ('只细段', set(FINE))):
    for j, nm in enumerate(NAMES):
        if nm not in keep:
            V0[:, 2 * j:2 * j + 2] = False
    run('%s（M0 口径，剔掉另一半）' % tag, FP0, V0)
    FP0, V0 = build(MA, NA, 1)      # 复原
