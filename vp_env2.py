# -*- coding: utf-8 -*-
"""声纹 v7：48kHz 原始波形级的高分辨率包络分析。

关键修正：
  之前在 21ms 窗的能量包络上量「上升时间」，而击球冲击的上升沿只有 1~3ms，
  分辨率不够 → 判据全程失效。
  这里用 0.67ms 短窗 / 0.17ms 步长的包络，直接量「10%→90% 用了多少毫秒」。

物理：
  球拍击球 = 碰撞（collision）→ 上升沿 0.3~2ms，几乎垂直
  球鞋摩擦 = 摩擦（friction）→ 上升沿 5~40ms，斜坡
  球落地   = 碰撞但更闷 → 上升沿也短，低频占比高
"""
import numpy as np

SR = 48000
FRAME = 32        # 0.67ms
HOP = 8           # 0.17ms


def bandpass(x, sr, lo, hi):
    n = len(x)
    nf = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(x, nf)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    X[(f < lo) | (f > hi)] = 0
    y = np.fft.irfft(X, nf)[:n]
    return y


def fast_env(x, frame=FRAME, hop=HOP):
    """短窗 max|x| 包络（对瞬态敏感，比 RMS 好）。"""
    n = len(x)
    nf = (n - frame) // hop + 1
    idx = np.arange(frame)[None, :] + hop * np.arange(nf)[:, None]
    a = np.abs(x[idx])
    return a.max(axis=1), hop


def sharp_features(x_bp, sr, t0, env, hop, span_ms=60.0, pre_ms=30.0):
    """在事件时刻量上升/下降沿与频谱锐度。"""
    ms_per = hop / sr * 1000.0
    i0 = int((t0 - pre_ms) / ms_per)
    i1 = int((t0 + span_ms) / ms_per)
    if i0 < 0 or i1 >= len(env):
        return None
    e = env[i0:i1]
    p = int(np.argmax(e))
    if e[p] <= 0:
        return None
    a = float(e[p])

    def back(fr):
        for j in range(p, -1, -1):
            if e[j] <= a * fr:
                return j
        return 0

    def fwd(fr):
        for j in range(p, len(e)):
            if e[j] <= a * fr:
                return j
        return len(e) - 1

    rise_10_90 = (back(0.90) - back(0.10)) * ms_per
    rise_20_80 = (back(0.80) - back(0.20)) * ms_per
    fall_90_10 = (fwd(0.10) - back(0.90)) * ms_per
    # 「越冲越快」：上升段的最大瞬时斜率（每毫秒多少 dB）
    seg = e[back(0.9):p + 1]
    if len(seg) > 2:
        db = 20 * np.log10(seg + 1e-12)
        slope = np.diff(db) / ms_per
        max_slope = float(slope.max())
        mean_slope = float(slope.mean())
    else:
        max_slope = 0.0
        mean_slope = 0.0
    # 峰后 30ms 内的能量占峰后 200ms 的比例（冲击衰减快）
    n30 = int(30.0 / ms_per)
    decay30 = float(e[p:p + n30].sum() / max(e[p:].sum(), 1e-12))
    return dict(rise_10_90=rise_10_90, rise_20_80=rise_20_80,
                fall_90_10=fall_90_10, max_slope=max_slope,
                mean_slope=mean_slope, decay30=decay30,
                env_pk=a, env_ratio=float(e[p] / max(np.median(e) + 1e-12, 1e-12)))
