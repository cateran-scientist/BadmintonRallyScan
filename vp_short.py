# -*- coding: utf-8 -*-
"""声纹 v6：短窗高分辨率冲击分析（48kHz，窗长 2.7ms / 5.3ms）。

上一版的错误：分析窗 21ms，把 1ms 的冲击上升沿抹平了，所以「上升时间」毫无区分度。
这一版用 128/256 样本窗（2.7/5.3ms），hop 16 样本（0.33ms）。
"""
import numpy as np

SR = 48000
WIN = 256          # 5.33ms
HOP = 16           # 0.33ms
NF = 512           # FFT 补零到 512 → 93.75Hz 分辨率


def band_power(x, sr=SR):
    """返回 (freq, power_matrix)，窗长 WIN，步长 HOP。"""
    n = len(x)
    if n < WIN:
        return None, None
    nfr = 1 + (n - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(nfr)[:, None]
    w = np.hanning(WIN)
    S = np.abs(np.fft.rfft(x[idx] * w, n=NF, axis=1)).T ** 2
    f = np.fft.rfftfreq(NF, 1.0 / sr)
    return f, S


def hf_bands(f):
    """按频率切几段：低(150-700) 中(700-2500) 高(2500-8000)"""
    return dict(low=(f >= 150) & (f < 700),
                mid=(f >= 700) & (f < 2500),
                high=(f >= 2500) & (f < 8000))


def short_win_feats(x, sr, t0, f, S, span_ms=120.0):
    """在事件点附近做短窗分析。返回冲击判据。"""
    ms_per = HOP / sr * 1000.0
    i0 = int((t0 - 0.010) * 1000 / ms_per)
    nfr = int(span_ms / ms_per)
    if i0 < 0 or i0 + nfr > S.shape[1]:
        return None
    bands = hf_bands(f)
    res = {}

    def bpow(name):
        m = bands[name]
        return S[m, i0:i0 + nfr].sum(axis=0) + 1e-12

    tot = bpow('low') + bpow('mid') + bpow('high')
    env = 10 * np.log10(tot)

    # 峰值位置
    p = int(np.argmax(env))
    # 上升：峰前 12dB 用了多少 ms
    lo = p
    while lo > 0 and env[lo] > env[p] - 12:
        lo -= 1
    attack_ms = (p - lo) * ms_per

    # 冲击能量占比：峰前后 5ms 内的能量 / 整个 120ms 窗
    n5 = max(1, int(5.0 / ms_per))
    imp_all = float(tot[max(0, p - n5):p + n5].sum() / tot.sum())
    hf = bpow('high')
    imp_hf = float(hf[max(0, p - n5):p + n5].sum() / hf.sum())
    mid = bpow('mid')
    imp_mid = float(mid[max(0, p - n5):p + n5].sum() / mid.sum())
    low = bpow('low')
    imp_low = float(low[max(0, p - n5):p + n5].sum() / low.sum())

    # 频谱质心（峰附近 10ms）
    seg = S[:, i0 + max(0, p - n5):i0 + p + n5].sum(axis=1) + 1e-12
    m = (f >= 150) & (f < 8000)
    centroid = float((f[m] * seg[m]).sum() / seg[m].sum())
    # 谱平坦度（噪声=高）
    flat = float(np.exp(np.log(seg[m]).mean()) / seg[m].mean())
    # 高频占比
    hf_frac = float(seg[bands['high']].sum() / seg[m].sum())

    # 上升斜率 dB/ms（最大）
    dd = np.diff(env) / ms_per
    max_slope = float(dd.max())

    # 衰减：峰后降到 -15dB
    thr = env[p] - 15
    q = p
    while q < len(env) - 1 and env[q] > thr:
        q += 1
    decay_ms = (q - p) * ms_per

    res.update(attack_ms=attack_ms, imp_all=imp_all, imp_hf=imp_hf,
               imp_mid=imp_mid, imp_low=imp_low, centroid=centroid,
               flat=flat, hf_frac=hf_frac, max_slope=max_slope,
               decay_ms=decay_ms, peak_db=float(env[p]))
    return res
