# -*- coding: utf-8 -*-
"""声纹 v4：log-mel 时频谱图模板匹配（正规声纹做法）。

要点：
1) 用「减本底谱图」—— 每个事件都减掉自己前 120ms 的环境本底，消除场地/混响差异
2) 谱图而非波形—— 击球波形每次不同，但「谱形+时序」稳定
3) 模板用多模板（每个击球一个），取最小距离
"""
import numpy as np

SR = 48000
NFFT = 1024
HOP = 128          # 2.67ms
NMEL = 40
PRE = 0.025        # 事件前 25ms
POST = 0.065       # 事件后 65ms
BGB = 0.120        # 本底窗长度


NFRAME = 34         # 事件谱图的帧数（固定尺寸，便于向量比对）


def mel_fb(nmel=NMEL, sr=SR, nfft=NFFT, lo=150, hi=8000):
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    mel = lambda x: 2595 * np.log10(1 + x / 700.0)
    imel = lambda x: 700 * (10 ** (x / 2595.0) - 1)
    mels = np.linspace(mel(lo), mel(hi), nmel + 2)
    hz = imel(mels)
    fb = np.zeros((nmel, len(f)))
    for i in range(nmel):
        l, c, r = hz[i], hz[i + 1], hz[i + 2]
        left = (f >= l) & (f < c)
        right = (f >= c) & (f <= r)
        if left.any():
            fb[i, left] = (f[left] - l) / max(c - l, 1e-9)
        if right.any():
            fb[i, right] = (r - f[right]) / max(r - c, 1e-9)
    return fb


FB = mel_fb()


def spec_matrix(x, sr=SR):
    """全片 log-mel 能量矩阵 (NMEL, nfr)，单位 dB。"""
    n = len(x)
    nfrm = 1 + max(0, (n - NFFT) // HOP)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nfrm)[:, None]
    frames = x[idx].astype(np.float64)
    w = np.hanning(NFFT)
    S = np.abs(np.fft.rfft(frames * w, axis=1)).T
    M = FB @ (S ** 2)
    return 10 * np.log10(M + 1e-9)


def event_spectrogram(M, t0, sr=SR):
    """取事件时刻的谱图（减本底、归一化）。返回固定尺寸 (NMEL, NFRAME) 或 None。"""
    ms_per = HOP / sr * 1000.0
    i0 = int(round((t0 - PRE) * 1000 / ms_per))
    i1 = i0 + NFRAME
    b0 = int(round((t0 - BGB - PRE) * 1000 / ms_per))
    b1 = int(round((t0 - PRE) * 1000 / ms_per))
    if i0 < 0 or i1 > M.shape[1] or b1 - b0 < 3:
        return None
    seg = M[:, i0:i1].copy()
    base = np.median(M[:, b0:b1], axis=1, keepdims=True)
    seg = seg - base                 # 减本底
    seg = np.clip(seg, -6, 40)       # 抬升 dB
    seg = seg - seg.max()            # 归一化
    return seg


def flatten(seg):
    return seg.ravel()


def dist(a, b):
    """归一化后的谱图欧氏距离（越小越像）。"""
    d = a - b
    return float(np.sqrt((d * d).mean()))
