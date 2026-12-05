# -*- coding: utf-8 -*-
"""最终规则验证（与流水线同款生成）+ STRENGTH 重标定 → sig/audio_front.json"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_front import (FP, load_marks, band_levels, rises_of, coverage,
                         coverage_sym, density, delta_spectrum, auc, ROOT, SR, WIN, HOP)

marks = load_marks()
spec = np.load(os.path.join(ROOT, 'sig', 'vp5_spec.npy'))
lv, f, pw = band_levels(spec)
rb = rises_of(lv)
n = spec.shape[0]
r2l = np.sort(rb, axis=1)[:, 2]
rmx = rb.max(axis=1)
rhf = rb[:, 3]
r2s = np.sort(rb, axis=1)[:, 1]


def local_thr(rise, K, floor):
    edges = np.arange(0, len(rise), 200)
    local = np.array([np.percentile(rise[max(e - 180, 0):e + 200], 90) for e in edges])
    if len(edges) == 1:
        return np.full(len(rise), max(floor, K * local[0]))
    return np.maximum(floor, K * np.interp(np.arange(len(rise)), edges, local))


def gen_events(rule_mask, strength):
    """流水线同款：admitted 帧 → 210ms 合并留最强"""
    ks = np.flatnonzero(rule_mask & (strength >= 1.0))
    out, last = [], -9.0
    for k in ks:
        t = (k * HOP + WIN / 2) / SR
        if out and t - last < 0.21:
            if strength[k] > out[-1][1]:
                out[-1] = (t, float(strength[k]), int(k))
        else:
            out.append((t, float(strength[k]), int(k)))
            last = t
    return out


print('== 流水线同款：2nd大 strength = r2l / max(3, K*p90)；OR 规则合并 ==')
for K in (1.4, 1.6):
    thr = local_thr(r2l, K, 3.0)
    st = r2l / thr
    for fM, fH in ((4.0, 3.0), (5.0, 3.0), (9e9, 0.0)):   # 最后一个是「不加 OR」
        mask = np.ones(n, bool) if fM > 1e8 else ((rmx >= fM) & (rhf >= fH))
        evs = gen_events(mask, st)
        cov, h = coverage(evs, marks)
        covs, _ = coverage_sym(evs, marks)
        dm, inmark = density(evs, marks)
        print('  K=%.1f OR(max>=%.0f,hf>=%.0f): 命中 %2d/%d  ±0.4 %3.0f%%  密度 %3.0f/min  区间内 %d'
              % (K, fM, fH, h, len(marks), 100 * covs, dm, inmark))

# ---- 选定 K=1.6 + OR(4,3)，标定 STRENGTH ----
K, floor, fM, fH = 1.6, 3.0, 4.0, 3.0
thr = local_thr(r2l, K, floor)
st = r2l / thr
mask = (rmx >= fM) & (rhf >= fH)
evs = gen_events(mask, st)
et = np.array([e[0] for e in evs])
es = np.array([e[1] for e in evs])
# 事件匹配标记（声音窗 [m-0.65, m+0.15]，一事件至多匹配一标记，标记优先最近）
matched = np.zeros(len(evs), bool)
for m in marks:
    if not len(et):
        break
    j = int(np.argmin(np.abs(et - (m - 0.25))))
    if abs(et[j] - (m - 0.25)) < 0.40:
        matched[j] = True
print('\n事件 %d：匹配标记 %d，未匹配 %d' % (len(evs), matched.sum(), (~matched).sum()))
print('strength 分布  匹配: p10 %.2f p25 %.2f p50 %.2f   未匹配: p50 %.2f p90 %.2f'
      % (*np.percentile(es[matched], [10, 25, 50]), np.median(es[~matched]), np.percentile(es[~matched], 90)))
print('AUC(strength 区分 匹配/未匹配) = %.3f' % auc(es[matched], es[~matched]))
for s in (1.10, 1.30, 1.50, 1.80, 2.20):
    kept = es >= s
    covs, h2 = coverage([e for e, kk in zip(evs, kept) if kk], marks)
    print('  强击球门 STRENGTH=%.2f：事件 %4d（%.0f/min），标记命中 %d/%d'
          % (s, kept.sum(), kept.sum() / 600.6 * 60 if False else kept.sum() / 10.01,
             h2, len(marks)))

# 强度门槛下时间偏差（匹配事件 - 标记，应为负 ~ -0.25s）
sok = matched & (es >= 1.30)
dev = et[sok] - np.array([marks[np.argmin(np.abs(marks - 0.25 - t))] for t in et[sok]])
print('\n强事件相对按键的时间偏差：中位 %+.2fs  p10 %+.2f  p90 %+.2f'
      % (np.median(dev), np.percentile(dev, 10), np.percentile(dev, 90)))

# ---- 对照：现状（第 2 小, 7dB, 3.1）----（用同款生成器跑出「它到底多少」）
thr_s = local_thr(r2s, 3.1, 7.0)
st_s = r2s / thr_s
evs_s = gen_events(np.ones(n, bool), st_s)
cov_s, h_s = coverage(evs_s, marks)
covs_s, _ = coverage_sym(evs_s, marks)
dm_s, inmark_s = density(evs_s, marks)
print('\n对照·现状规则(第2小 floor7 K3.1)：命中 %d/%d  ±0.4 %.0f%%  密度 %.0f/min  区间内 %d'
      % (h_s, len(marks), 100 * covs_s, dm_s, inmark_s))

json.dump(dict(stat='2nd_large', floor=floor, k=K, or_max=fM, or_hf=fH, merge=0.21,
               strength=1.30, win=WIN, hop=HOP, sr=SR,
               coverage_old=float(covs_s), coverage_new=float(coverage(evs, marks)[0]),
               n_events_old=int(len(evs_s)), n_events_new=int(len(evs))),
          open(os.path.join(ROOT, 'sig', 'audio_front.json'), 'w'), ensure_ascii=False, indent=1)
print('\n已保存 sig/audio_front.json')
