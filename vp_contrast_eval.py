# -*- coding: utf-8 -*-
"""阶段 L：谱对比图渲染（hit / land / 候选球鞋）+ 高频主导瞬态普查。"""
import json
import numpy as np
import cv2
import vp_evt as E
import vp_imp as IM
import vp_contrast as CT

SR = 48000
rows = json.load(open('sig/short_rows.json', encoding='utf-8'))
x, sr = E.read_wav('sig/clean48_175s.wav')

# 造等 mel 间隔的频带矩阵（用于对比图）
NB = 40
L, hop = IM.logmel(x, sr)
hop_ms = IM.HOP / SR * 1000.0

# 高频主导瞬态普查：直接看全片高频带能量的局部突变
f, S = None, None
from vp_short import band_power, hf_bands
f, S = band_power(x, sr)
bands = hf_bands(f)
nfr = S.shape[1]
hop2 = SH_HOP = 16
ms_per = hop2 / SR * 1000.0

print('扫高频主导瞬态...')
# 高频带(2500-8000)总能量的 20ms 滑窗能量
hfE = S[bands['high']].sum(axis=0)
w = int(20.0 / ms_per)
c = np.concatenate([[0.0], np.cumsum(hfE)])
sm = (c[w:] - c[:-w]) / w
d = np.diff(sm, prepend=sm[0])
d[d < 0] = 0.0
# 自适应阈值
from numpy.lib.stride_tricks import sliding_window_view
W = int(300 / ms_per) | 1
bg = np.median(sliding_window_view(d, W), axis=1)
bg = np.concatenate([np.full(W // 2, bg[0]), bg, np.full(W // 2, bg[-1])])[:len(d)]
score = d - 2.0 * bg
pk = []
i = 0
gap = int(60 / ms_per)
while i < len(score):
    if score[i] > 0:
        j = i
        while j + 1 < len(score) and score[j + 1] >= score[j]:
            j += 1
        pk.append(i)
        i = j + 1
    else:
        i += 1
merged = []
for p in pk:
    if merged and p - merged[-1] < gap:
        if score[p] > score[merged[-1]]:
            merged[-1] = p
    else:
        merged.append(p)
t_hf = (np.array(merged) * hop2 + 200) / SR
print('高频主导瞬态 %d 个（%.1f 个/秒）' % (len(t_hf), len(t_hf) / 175))

HITS = np.array(sorted(float(v) for v in json.load(open('app_state.json', encoding='utf-8'))[
    [k for k in json.load(open('app_state.json', encoding='utf-8')) if k.lower().endswith('annot.mp4')][0]]['hits']))
LAND = np.array(sorted(float(v) for v in json.load(open('app_state.json', encoding='utf-8'))[
    [k for k in json.load(open('app_state.json', encoding='utf-8')) if k.lower().endswith('annot.mp4')][0]]['landings']))
HITS = HITS[HITS < 175]
LAND = LAND[LAND < 175]
hit_t = rows and np.array([r['t'] for r in rows if r['label'] == 'hit'])
land_t = np.array([r['t'] for r in rows if r['label'] == 'land'])

near_hit = np.array([np.min(np.abs(t_hf - h)) for h in HITS])
print('高频瞬态离最近人标击球的距离: 中位 %.3f' % np.median(near_hit))

# 高频瞬态里有多少落在击球时刻上
on_hit = int((near_hit <= 0.12).sum())
print('落在人标击球 ±0.12s 内的高频瞬态: %d / %d 拍' % (on_hit, len(HITS)))

# 画图：4 个 HIT + 4 个 LAND + 6 个「远离击球的高频瞬态」
def pick(arr, cond, n):
    out = [a for a in arr if cond(a)]
    return out[:n]

shoe_times = [t for t in t_hf
              if np.min(np.abs(t_hf - t)) >= 0 and
              (np.min(np.abs(HITS - t)) > 0.8 if len(HITS) else True) and
              (np.min(np.abs(LAND - t)) > 0.8 if len(LAND) else True)]
print('远离击球/落地的高频瞬态: %d 个' % len(shoe_times))

items = []
for t in [r['t'] for r in rows if r['label'] == 'hit'][:4]:
    items.append(('HIT', t))
for t in [r['t'] for r in rows if r['label'] == 'land'][:4]:
    items.append(('LAND', t))
for t in shoe_times[:6]:
    items.append(('HF?', t))

W_, H_, COLS = 520, 240, 4
nrow = int(np.ceil(len(items) / COLS))
canvas = np.full((H_ * nrow, W_ * COLS, 3), 18, np.uint8)
for idx, (k, t) in enumerate(items):
    p = CT.render_contrast(L, hop_ms, 'sig/_c.png', title='%s t=%.2f' % (k, t), t0=t)
    if p is None:
        continue
    im = cv2.imread(p)
    r, c = idx // COLS, idx % COLS
    canvas[r * H_:(r + 1) * H_, c * W_:(c + 1) * W_] = im
cv2.imwrite('sig/contrast_cmp.png', canvas)
print('已保存 sig/contrast_cmp.png  (%d 个样本)' % len(items))
json.dump(shoe_times, open('sig/hf_times.json', 'w'))
