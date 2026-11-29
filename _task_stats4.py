# -*- coding: utf-8 -*-
"""击球瞬间的「运动时间形状」：平均轮廓、上升/衰减、与随机时刻对比"""
import json
import numpy as np

near = np.load('sig/mot_near.npy')
FPS = 10.0
mt = np.arange(len(near)) / FPS

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
H = np.array(sorted(st[KEY]['hits']))
A = np.array(sorted(x[0] for x in st[KEY]['auto_hits']))

OFF = np.arange(-10, 13) * 0.1          # -1.0 .. +1.2s
prof = []
for h in H:
    idx = np.searchsorted(mt, h + OFF)
    idx = np.clip(idx, 0, len(near) - 1)
    prof.append(near[idx])
P = np.array(prof)                       # 90 x 23
base = P[:, :3].mean(axis=1, keepdims=True)   # -1.0..-0.8 作为基线
Pn = (P - base) / np.maximum(P.max(axis=1, keepdims=True) - base, 1e-4)
print('平均相对轮廓（基线= -1.0..-0.8s，峰值=1）：')
for k, o in enumerate(OFF):
    if abs(o * 10 - round(o * 10)) < 1e-6 and round(o * 10) % 2 == 0:
        print('  %+.1fs  %.2f' % (o, Pn[:, k].mean()))

# 峰值位置（相对标记）
pk = P.argmax(axis=1)
print('\n峰值偏移 p10/50/90: %s s' % np.percentile(OFF[pk], [10, 50, 90]).round(2))
print('峰后 0.4s 仍 >= 峰 70%% 的比例: %.2f' %
      np.mean([P[i, min(len(OFF) - 1, pk[i] + 4)] >= 0.7 * P[i, pk[i]] for i in range(len(H))]))
print('峰前 0.4s 已 >= 峰 70%% 的比例: %.2f' %
      np.mean([P[i, max(0, pk[i] - 4)] >= 0.7 * P[i, pk[i]] for i in range(len(H))]))

# 随机时刻同样计算，比较“爆发度” = 峰 / 前后 1s 均值
rng = np.random.default_rng(1)
cand = np.array([t for t in np.arange(3, 597, 1.0) if np.min(np.abs(H - t)) > 2.0])
pick = rng.choice(cand, 300, replace=False)
R = []
for t in pick:
    idx = np.clip(np.searchsorted(mt, t + OFF), 0, len(near) - 1)
    R.append(near[idx])
R = np.array(R)
burst_h = P.max(axis=1) / np.maximum(P.mean(axis=1), 1e-4)
burst_r = R.max(axis=1) / np.maximum(R.mean(axis=1), 1e-4)
print('\n爆发度（峰/均值）击球 p50=%.2f  随机 p50=%.2f' %
      (np.median(burst_h), np.median(burst_r)))

# 音频强度与运动峰值的关系
d = np.load('sig/vp5.npz', allow_pickle=True)
sp = d['strength_pos']
mp = P.max(axis=1)
print('音频 strength 与运动峰值的相关 r=%.2f' % np.corrcoef(sp, mp)[0, 1])
