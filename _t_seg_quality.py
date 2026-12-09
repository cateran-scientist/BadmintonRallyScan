# -*- coding: utf-8 -*-
"""诊断：为什么用人形 mask 裁剪没有改善（2026-12-09，只读）

三件事：
 (1) 每段的「人形内像素占比」分布；M0 判错的那几段是不是覆盖率特别低
     → 若是，mask 可以当**质量门**（标记不可信段），而不是颜色修正器
 (2) 郭/梁 那对在 M0→M1 下，差异集中在哪些部位（为什么 M1 会把它误合）
 (3) 骨架段中心离人形 mask 有多远（「位置错」的直接度量）
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20
MIN_IN = 15

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; NA = z['na']; NI = z['ni']; MA = z['ma']; MI = z['mi']; CN = z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES)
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
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]),
                     ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i

print('===== (1) 每段人形内像素占比（段内逐帧中位）=====')
rows = []
for sx in segs:
    ks = sx['ks']
    na = NA[ks].sum(1); ni = NI[ks].sum(1)
    cov = np.where(na > 0, ni / np.maximum(1, na), np.nan)
    rows.append((float(np.nanmedian(cov)), sx))
rows.sort()
print('  全体 %d 段：最小 %.3f  p10 %.3f  中位 %.3f  最大 %.3f'
      % (len(rows), rows[0][0], np.percentile([r[0] for r in rows], 10),
         np.median([r[0] for r in rows]), rows[-1][0]))
print('  最差的 8 段：')
for v, sx in rows[:8]:
    print('    %.3f  #%-3d %-6s %4d-%4d（%3d 帧）' % (v, sx['tid'], HN[sx['who']], sx['f0'], sx['f1'],
                                                    len(sx['ks'])))

BAD = [(2, 86), (32, 4345), (32, 5080), (2, 0), (6, 345), (31, 3271)]
print('\n  M0 判错 7 对涉及的段：')
for sx in segs:
    if (sx['tid'], sx['f0']) in [(b[0], b[1]) for b in BAD]:
        ks = sx['ks']
        na = NA[ks].sum(1); ni = NI[ks].sum(1)
        cov = np.where(na > 0, ni / np.maximum(1, na), np.nan)
        print('    #%-3d %-6s %4d-%4d  覆盖率 %.3f（p10 %.3f）'
              % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'],
                 float(np.nanmedian(cov)), float(np.nanpercentile(cov, 10))))

print('\n===== (2) 郭/梁：M0 与 M1 的逐段差（a,b 各一列，取绝对差最大的 8 段）=====')
P = {}
for sx in segs:
    ks = sx['ks']
    if sx['tid'] == 1:
        P['guo'] = (sx, ks)
    if sx['tid'] == 3 and sx['f0'] == 0:
        P['liang'] = (sx, ks)
if len(P) == 2:
    ga, ka = P['guo']; lb, kb = P['liang']
    for tag, arr in (('M0', MA), ('M1', MI)):
        # 段级 = 置信度加权中值（这里用中值近似）
        fa = np.nanmedian(arr[ka].reshape(len(ka), -1), 0)
        fb = np.nanmedian(arr[kb].reshape(len(kb), -1), 0)
        dd = np.abs(fa - fb)
        idx = np.argsort(-dd)[:8]
        print('  %s 前 8 大差异维：' % tag)
        for i in idx:
            print('    %-8s %s  Δ=%5.2f  (郭 %6.2f / 梁 %6.2f)'
                  % (NAMES[i // 2], 'ab'[i % 2], dd[i], fa[i], fb[i]))
        print('    两段总差（L1） %.1f' % dd.sum())

print('\n===== (3) 骨架段中心 vs 人形 mask：段内像素在 mask 外的绝对量 =====')
print('  这是「掩膜位置错」的直接度量：中心错了，圆盘整个压在背景上。')
tot = 0; dead = 0
for sx in segs:
    ks = sx['ks']
    na = NA[ks]; ni = NI[ks]
    bad = ((na >= 8) & (ni < MIN_IN)).sum()
    tot += int((na >= 8).sum())
    dead += int(bad)
print('  段-帧里「有像素但人形内不足 %d px」的占 %.2f%%（%d / %d）'
      % (MIN_IN, 100.0 * dead / max(1, tot), dead, tot))
