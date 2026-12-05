# -*- coding: utf-8 -*-
"""绝对地板版音频规则标定。

背景：全自适应阈值（floor=3, K=1.4）把检测率推到 68%，但把邻场击球也放进来
（候选级真假 AUC 只有 0.65/0.68/0.72），精度崩到 35%。v7 时代精度 74% 靠的是
绝对 7dB 地板（远场击球的高频抬升天然低）。本脚本在「自适应归一化」和
「绝对地板保距离信息」之间找平衡，并顺手定 DOUBLE_SPAN（声音时间轴）。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_front import (FP, load_marks, band_levels, rises_of, ROOT, SR, WIN, HOP)

marks = load_marks()
spec = np.load(os.path.join(ROOT, 'sig', 'vp5_spec.npy'))
lv, f, pw = band_levels(spec)
rb = rises_of(lv)
n = spec.shape[0]
r2l = np.sort(rb, axis=1)[:, 2]
rhf = rb[:, 3]
rmx = rb.max(axis=1)

from numpy.lib.stride_tricks import sliding_window_view
k9 = 9
pad = np.r_[np.full(k9, r2l[0]), r2l]
bg90 = np.array([np.percentile(pad[max(0, i - 189):i + 11], 90) for i in range(n)])
K = 1.6
thr_ad = np.maximum(3.0, K * np.maximum.accumulate(np.minimum.accumulate(bg90)))
# 简化：直接用分块 p90（与 events() 同口径）
edges = np.arange(0, n, 200)
local = np.array([np.percentile(r2l[max(e - 180, 0):e + 200], 90) for e in edges])
thr_ad = np.maximum(3.0, K * np.interp(np.arange(n), edges, local))


def gen(admit, score, merge=0.21):
    ks = np.flatnonzero(admit)
    out, last = [], -9.0
    for kk in ks:
        t = (kk * HOP + WIN / 2) / SR
        if out and t - last < merge:
            if score[kk] > out[-1][1]:
                out[-1] = (t, float(score[kk]), int(kk))
        else:
            out.append((t, float(score[kk]), int(kk)))
            last = t
    return out


def cov(evs, lo=-0.55, hi=0.05):
    et = np.array([e[0] for e in evs]) if evs else np.array([])
    return sum(1 for m in marks if len(et) and np.any((et >= m + lo) & (et <= m + hi)))


def cov_sym(evs, tol=0.40):
    et = np.array([e[0] for e in evs]) if evs else np.array([])
    return sum(1 for m in marks if len(et) and np.any(np.abs(et - m) <= tol))


print('== 规则网格：主通道 r2l >= max(F2, K*p90) [AND/OFF hf地板] + 可选 OR 补充 ==')
print('%7s %5s %5s | %7s %7s | %6s' % ('HF地板', 'F2', 'K', '覆盖55', '±0.4', '全片数'))
rows = []
for hf_floor in (99.0, 8.0, 7.0, 6.0, 5.0):     # 99 = 不设
    for F2 in (3.0, 5.0, 6.0):
        st = r2l / thr_ad
        admit = (st >= 1.0) & (rhf >= hf_floor)
        evs = gen(admit, st)
        c1, c2 = cov(evs), cov_sym(evs)
        rows.append((len(evs), hf_floor, F2, c1, c2, evs))
        print('%7s %5.1f %5.1f | %6d/91 %7d/91 | %6d'
              % (str(hf_floor) if hf_floor < 99 else '不设', F2, K, c1, c2, len(evs)))

# OR 补充通道捞软拍：主通道(带 hf 地板) OR (rmax>=MA 且 rhf>=HA)
print('\n== 主通道 + OR 补充（max/hf 绝对抬升）==')
st = r2l / thr_ad
main = (st >= 1.0) & (rhf >= 6.0)
for MA in (8.0, 10.0, 12.0):
    for HA in (4.0, 5.0, 6.0):
        admit = main | ((rmx >= MA) & (rhf >= HA))
        evs = gen(admit, st)
        print('  OR(max>=%2.0f, hf>=%2.0f): 覆盖 %2d/91  ±0.4 %2d/91  全片 %d'
              % (MA, HA, cov(evs), cov_sym(evs), len(evs)))

# ---- 声音时间轴上的 DOUBLE_SPAN：相邻标记的「最近候选对」间隔 ----
print('\n== 相邻标记对（按键间隔 <0.9s）的声音间隔 ==')
et_all = []
base_admit = (st >= 1.0) & (rhf >= 6.0)
base_evs = gen(base_admit | ((rmx >= 10) & (rhf >= 5)), st)
et_all = np.array([e[0] for e in base_evs])
gaps_snd = []
for i in range(len(marks) - 1):
    g_btn = marks[i + 1] - marks[i]
    if g_btn > 0.9:
        continue
    # 各自最近的候选（±0.45）
    a = et_all[np.argmin(np.abs(et_all - (marks[i] - 0.25)))]
    b = et_all[np.argmin(np.abs(et_all - (marks[i + 1] - 0.25)))]
    if abs(a - (marks[i] - 0.25)) < 0.45 and abs(b - (marks[i + 1] - 0.25)) < 0.45:
        gaps_snd.append(b - a)
gaps_snd = np.array(gaps_snd)
print('  n=%d  min %.3f  p5 %.3f  p10 %.3f  p25 %.3f  中位 %.3f'
      % (len(gaps_snd), gaps_snd.min(), *np.percentile(gaps_snd, [5, 10, 25, 50])))
print('  → DOUBLE_SPAN（声音轴）应设为 min 之下：建议 0.28s（现值 0.45s 会吃真拍）')
