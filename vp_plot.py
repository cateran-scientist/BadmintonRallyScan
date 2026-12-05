# -*- coding: utf-8 -*-
"""击球声 vs 各类非击球声的波形/频谱对比网格（4x4）。"""
import wave

import cv2
import numpy as np

SR = 16000
WIN, HOP = 512, 128


def load_wav(path):
    with wave.open(path, 'rb') as w:
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
    return x / 32768.0


x = load_wav('sig/seg0_200s.wav')
freq = np.fft.rfftfreq(WIN, 1.0 / SR)

F = np.load('sig/clean_feats.npy')
T = np.load('sig/clean_ev_t.npy')
oof = np.load('sig/clean_oof.npy')
pos = np.load('sig/clean_pos.npy')
pos_serve = np.load('sig/clean_pos_serve.npy')
neg = ~pos & ~pos_serve

# 负样本里挑「高频占比最高」的（最可能是球鞋摩擦声）和「低频占比最高」的（落地声）
hi_ratio = F[neg, 8]
lo_ratio = F[neg, 7]
neg_idx = np.flatnonzero(neg)
shoe = neg_idx[np.argsort(-hi_ratio)[:5]]
land = neg_idx[np.argsort(-lo_ratio)[:5]]

HIT = [14.81, 42.75, 92.44, 100.0, 152.68]
cells = [('HIT %.2f' % t, t) for t in HIT] + \
        [('SHOE %.2f' % T[i], T[i]) for i in shoe[:4]] + \
        [('LAND %.2f' % T[i], T[i]) for i in land[:4]] + \
        [('FP %.2f' % T[i], T[i]) for i in np.flatnonzero(neg & (oof > 0.8))[:3]]

CW, CH, NH = 300, 300, 4
img = np.full((CH * NH, CW * 4, 3), 255, np.uint8)

for ci, (tag, t) in enumerate(cells):
    a, b = int((t - 0.25) * SR), int((t + 0.35) * SR)
    seg = x[a:b]
    n = (len(seg) - WIN) // HOP + 1
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    fr = seg[idx] * np.hanning(WIN)[None, :]
    S = np.abs(np.fft.rfft(fr, axis=1)).T          # (freq,time)
    D = 20 * np.log10(S + 1e-6)
    D = np.clip((D + 55) / 55 * 255, 0, 255).astype(np.uint8)
    spec_img = cv2.applyColorMap(cv2.resize(D, (CW, 110)), cv2.COLORMAP_TURBO)
    r, c = ci // 4, ci % 4
    y0, x0 = r * CH, c * CW
    img[y0:y0 + 110, x0:x0 + CW] = spec_img
    # 原始波形
    wv = seg[:CW * 2:2]
    wv = wv - wv.mean()
    wv = wv / max(1e-6, np.abs(wv).max()) * 60
    poly = np.stack([np.arange(len(wv)), 190 - wv], 1).astype(np.int32)
    cv2.polylines(img, [poly], False, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.line(img, (x0, 190), (x0 + CW, 190), (190, 190, 190), 1)
    # 包络（细）
    env = 20 * np.log10(S.sum(0) + 1e-9)
    env = (env - env.min()) / max(1e-9, env.max() - env.min())
    e = np.interp(np.linspace(0, len(env) - 1, CW), np.arange(len(env)), env)
    poly2 = np.stack([np.arange(CW), 285 - e * 75], 1).astype(np.int32)
    cv2.polylines(img, [poly2], False, (220, 120, 0), 1, cv2.LINE_AA)
    pk = int(np.argmax(env))
    px = int(pk / max(1, len(env) - 1) * CW)
    cv2.line(img, (x0 + px, 205), (x0 + px, 285), (0, 0, 220), 1)
    col = (0, 0, 220) if tag.startswith('HIT') else ((200, 120, 0) if tag.startswith('SHOE') else (0, 140, 0))
    cv2.putText(img, tag, (x0 + 4, y0 + 128), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0), (x0 + CW - 1, y0 + CH - 1), (150, 150, 150), 1)

cv2.imwrite('sig/hit_vs_fp.png', img)
print('已存 sig/hit_vs_fp.png', img.shape, '格子标签:', [c[0] for c in cells])
