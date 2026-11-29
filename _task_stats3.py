# -*- coding: utf-8 -*-
"""人工击球点的近场运动量特征：门控是否把它们挡掉了？与随机时刻的可分性"""
import json
import numpy as np

near = np.load('sig/mot_near.npy')
allm = np.load('sig/mot_old.npy')
FPS = 10.0
mt = np.arange(len(near)) / FPS

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
s = st[KEY]


def tv(x):
    return float(x) if isinstance(x, (int, float)) else float(x[0])


H = np.array(sorted(tv(h) for h in s['hits']))
A = np.array(sorted(tv(h) for h in s['auto_hits']))


def peak(t, s_=0.5, arr=near):
    i0 = max(0, int(np.searchsorted(mt, t - s_)))
    i1 = min(len(arr), int(np.searchsorted(mt, t + s_ * 1.5, side='right')))
    return float(arr[i0:i1].max()) if i1 > i0 else 0.0


def argpeak(t, s_=0.5, arr=near):
    i0 = max(0, int(np.searchsorted(mt, t - s_)))
    i1 = min(len(arr), int(np.searchsorted(mt, t + s_ * 1.5, side='right')))
    if i1 <= i0:
        return None
    k = i0 + int(np.argmax(arr[i0:i1]))
    return float(mt[k] - t)


Pn = np.array([peak(h) for h in H])
Pa = np.array([peak(h, arr=allm) for h in H])
off = np.array([argpeak(h) for h in H])

print('人工击球处近场峰值 p5/10/25/50/75/90:',
      np.percentile(Pn, [5, 10, 25, 50, 75, 90]).round(3))
print('       全场峰值 p5/10/50/90:', np.percentile(Pa, [5, 10, 50, 90]).round(3))
for th in (0.015, 0.018, 0.020, 0.025, 0.030, 0.035):
    print('  near peak >= %.3f : %d/%d (%.0f%%)' % (th, (Pn >= th).sum(), len(Pn), 100 * (Pn >= th).mean()))
print('运动峰值相对人工标记的时间偏移 p10/50/90:', np.percentile(off, [10, 50, 90]).round(2))

# 随机时刻（1s 网格，避开任何人工击球 ±2s）
rng = np.random.default_rng(0)
cand = np.arange(2, 598, 1.0)
cand = np.array([t for t in cand if np.min(np.abs(H - t)) > 2.0])
pick = rng.choice(cand, 400, replace=False)
Pr = np.array([peak(t) for t in pick])
print('随机时刻近场峰值 p50/75/90/95:', np.percentile(Pr, [50, 75, 90, 95]).round(3))
for th in (0.020, 0.030, 0.040):
    print('  随机 >= %.3f 的比例 %.2f' % (th, (Pr >= th).mean()))

# 33 个漏检点：它们的运动峰值是否也够（说明是音频侧漏的）
miss = [h for h in H if np.min(np.abs(A - h)) > 0.5]
Pm = np.array([peak(h) for h in miss])
print('\n33 个漏检点近场峰值 p10/50/90:', np.percentile(Pm, [10, 50, 90]).round(3))
print('  其中 >=0.030 的:', int((Pm >= 0.030).sum()), '/', len(Pm))
print('  其中 >=0.020 的:', int((Pm >= 0.020).sum()), '/', len(Pm))
