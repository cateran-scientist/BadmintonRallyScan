# -*- coding: utf-8 -*-
"""M1 到底切掉了什么：环有多宽 / 切掉的是不是纯背景（2026-12-10 00:1x）

用 na（胶囊像素数）与 ni（人形掩膜内像素数，M1 口径 ni≥15）反推：
  切掉比例 = 1 - ni/na
  每侧宽度 = (na - ni) / (2 × 等效段长)，等效段长 = na/(2r)，r = 0.09×框宽
再配合 |Δ(L,a,b)| 判断：切掉之后颜色变了多少 —— 变了才有收益，没变就是白折腾。
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA3, MI3, CN = z['meta'], z['na'], z['ni'], z['ma3'], z['mi3'], z['cn']
NAMES = [str(x) for x in z['names']]
NS = len(NAMES)
who = META[:, 3].astype(int)
bwp = META[:, 6].astype(np.float32)
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
r_px = np.maximum(3, np.round(bwp * 0.09))          # (N,)
R = np.repeat(r_px[:, None], NS, axis=1)            # (N, NS) 半宽 px
print('半宽 r 中位 %.1f px（全宽 2r 中位 %.1f px）；框宽中位 %.0f px'
      % (np.median(r_px), 2 * np.median(r_px), np.median(bwp)))
print()

print('=' * 100)
print('表 A  M1 切掉多少（只统计 ni≥15 的样本，即 M1 认为「有数据」的那些）')
print('=' * 100)
print('%-7s %8s %10s %10s %10s %12s %14s' % ('段', '样本', '胶囊px中位', '人形内中位', '切掉比例', '每侧切掉px', 'Δmax(L,a,b)'))
rows = []
for kind in ('torso', 'uarm', 'farm', 'thigh', 'shin', 'foot', 'head'):
    js = [j for j, nm in enumerate(NAMES) if nm.startswith(kind)]
    if not js:
        continue
    na = NA[:, js].astype(float); ni = NI[:, js].astype(float)
    ok = (na > 0) & (ni >= 15)
    if ok.sum() < 20:
        continue
    a1 = na[ok]; i1 = ni[ok]; r1 = R[:, js][ok]
    cut = 1.0 - i1.sum() / a1.sum()
    L_eq = a1 / np.maximum(2 * r1, 1)
    dpx = (a1 - i1) / np.maximum(2 * L_eq, 1)
    d_lab = np.abs(MA3[:, js][:, :, :] - MI3[:, js][:, :, :])[ok]      # (n,3)
    dmax = np.median(d_lab.max(1))
    print('%-7s %8d %10.0f %10.0f %9.1f%% %12.1f %14.2f'
          % (kind, int(ok.sum()), np.median(a1), np.median(i1), 100 * cut, np.median(dpx), dmax))
    rows.append((kind, np.median(a1), np.median(i1), cut, np.median(dpx), dmax))
print()
print('（胶囊面积是「线段 + 半圆头」的多边形面积；人形内面积是胶囊 ∩ 人形掩膜的实际像素数）')
print()

print('=' * 100)
print('表 B  M1 把段判成「没数据」的比例（ni < 15）——被整段丢掉的代价')
print('=' * 100)
print('%-7s %10s %12s' % ('段', 'M0 有数据', 'M1 丢弃'))
for kind in ('torso', 'uarm', 'farm', 'thigh', 'shin', 'foot', 'head'):
    js = [j for j, nm in enumerate(NAMES) if nm.startswith(kind)]
    na = NA[:, js]; ni = NI[:, js]
    ok0 = na > 0
    ok1 = (ni >= 15)
    print('%-7s %10d %11.1f%%' % (kind, int(ok0.sum()), 100.0 * (ok0 & ~ok1).sum() / max(1, int(ok0.sum()))))
print()

print('=' * 100)
print('表 C  按人：M1 切掉的比例 + 两版颜色差（谁被切得最狠）')
print('=' * 100)
print('%-8s %10s %10s %12s %12s' % ('姓名', '切掉比例', '每侧切px', 'ΔL中位', 'Δ(a,b)中位'))
for w in sorted(set(who.tolist())):
    na = NA[who == w].astype(float); ni = NI[who == w].astype(float)
    ok = (na > 0) & (ni >= 15)
    if ok.sum() < 20:
        continue
    a1 = na[ok]; i1 = ni[ok]
    cut = 1.0 - i1.sum() / a1.sum()
    d = np.abs(MA3[who == w] - MI3[who == w])[ok]
    print('%-8s %9.1f%% %10.1f %12.2f %12.2f'
          % (HN[w], 100 * cut, np.median((a1 - i1) / 2.0 / np.maximum(a1 / 20.0, 1)),
             np.median(d[:, 0]), np.median(d[:, 1:].max(1))))
