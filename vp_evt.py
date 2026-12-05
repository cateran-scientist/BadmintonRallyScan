# -*- coding: utf-8 -*-
"""纯音频事件提取：onset 检测 + 波形级/频谱级特征。

只用音频，不引入任何画面或运动信息。
"""
import wave
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def read_wav(path):
    w = wave.open(path, 'rb')
    n = w.getnframes()
    sr = w.getframerate()
    ch = w.getnchannels()
    x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x / 32768.0, sr


def rms_env(x, sr, win_ms=6.0, hop_ms=1.0):
    """1ms 步长的短时 RMS 包络（样本数对齐）。"""
    hop = max(1, int(sr * hop_ms / 1000))
    win = max(hop, int(sr * win_ms / 1000))
    a = np.abs(x)
    c = np.cumsum(a)
    env = (c[win:] - c[:-win]) / win
    env = np.concatenate([np.zeros(win), env])
    n = len(x) // hop
    return env[:n], hop


def find_onsets(env, hop, sr, k=3.2, min_gap_ms=90, bg_ms=150):
    """半波整流一阶差分 + 自适应中位数背景 + 局部极大 + 最小间隔合并。"""
    d = np.diff(env, prepend=env[0])
    d[d < 0] = 0.0
    W = int(bg_ms) | 1
    if len(d) > W:
        sw = sliding_window_view(d, W)
        bg = np.median(sw, axis=1)
        bg = np.concatenate([np.full(W // 2, bg[0]), bg, np.full(W // 2, bg[-1])])
    else:
        bg = np.full(len(d), np.median(d))
    strength = d - k * bg
    strength[strength < 0] = 0.0

    gap = max(1, int(min_gap_ms))
    peaks = []
    i = 0
    n = len(strength)
    while i < n:
        if strength[i] > 0:
            j = i
            while j + 1 < n and strength[j + 1] >= strength[j]:
                j += 1
            if strength[i] > 0:
                peaks.append(i)
            i = j + 1
        else:
            i += 1
    # 相邻峰合并（保留更强的）
    merged = []
    for p in peaks:
        if merged and (p - merged[-1]) < gap:
            if strength[p] > strength[merged[-1]]:
                merged[-1] = p
        else:
            merged.append(p)
    return np.array(merged, dtype=int), strength


def wave_features(x, sr, t0, pre_ms=25.0, post_ms=150.0):
    """事件时刻 t0 的波形级特征（时域冲击 vs 摩擦）。"""
    i0 = int(max(0, (t0 - pre_ms / 1000.0) * sr))
    i1 = int(min(len(x), (t0 + post_ms / 1000.0) * sr))
    seg = x[i0:i1]
    if len(seg) < 64:
        return None
    a = np.abs(seg)
    pk = int(np.argmax(a))
    amp = a[pk]
    if amp < 1e-4:
        return None

    def cross(frac, direction):
        thr = amp * frac
        if direction < 0:
            for j in range(pk, -1, -1):
                if a[j] <= thr:
                    return j
            return 0
        else:
            for j in range(pk, len(a)):
                if a[j] <= thr:
                    return j
            return len(a) - 1

    j10 = cross(0.10, -1)
    j90 = cross(0.90, -1)
    rise_ms = (pk - j90) / sr * 1000.0        # 10%->90% 上升时间
    rise0 = (pk - j10) / sr * 1000.0
    j20 = cross(0.20, +1)
    decay_ms = (j20 - pk) / sr * 1000.0        # 峰值->20% 衰减
    thr5 = amp * 0.05
    keep = a > thr5
    dur_ms = keep.sum() / sr * 1000.0
    # 事件前本底（-80ms~-25ms）的 RMS
    b0 = int(max(0, (t0 - 0.08) * sr))
    b1 = int(max(1, (t0 - 0.025) * sr))
    base = float(np.sqrt(np.mean(x[b0:b1] ** 2))) if b1 > b0 else 1e-6
    crest = amp / max(base, 1e-7)             # 峰值/本底比（冲击性强 → 大）
    # 事件窗口 RMS
    rms = float(np.sqrt(np.mean(seg ** 2)))
    crest_db = 20 * np.log10(crest)
    # 过零率（高频擦声 → 高）
    zc = float(np.mean(np.abs(np.diff(np.sign(seg))) > 0)) * sr / 2.0

    return dict(pk_ms=float(pk / sr * 1000.0),
                rise_ms=float(rise_ms), rise0_ms=float(rise0),
                decay_ms=float(decay_ms), dur_ms=float(dur_ms),
                crest_db=float(crest_db), rms_db=float(20 * np.log10(max(rms, 1e-7))),
                zcr=float(zc), amp=float(amp))


def spec_features(x, sr, t0, pre_ms=20.0, post_ms=80.0, nb=24):
    """事件频谱形状：对数频带能量占比 + 质心 + 平坦度 + 高低频比。"""
    i0 = int(max(0, (t0 - pre_ms / 1000.0) * sr))
    i1 = int(min(len(x), (t0 + post_ms / 1000.0) * sr))
    seg = x[i0:i1]
    if len(seg) < 256:
        return None
    n = len(seg)
    w = np.hanning(n)
    cur = np.abs(np.fft.rfft(seg * w)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / sr)

    # 事件前本底：同样长度的窗口（不足则左侧补零），保证频点对齐
    b1 = int(max(1, (t0 - 0.025) * sr))
    b0 = b1 - n
    if b0 < 0:
        pre = np.concatenate([np.zeros(-b0), x[:b1]])
    else:
        pre = x[b0:b1]
    pre_spec = np.abs(np.fft.rfft(pre * w)) ** 2

    m = (f >= 150) & (f < 7800)
    if not m.any():
        return None
    cur_m = cur[m]
    pre_m = pre_spec[m]
    d = 10 * np.log10((cur_m + 1e-12) / (pre_m + 1e-12))     # 抬升 dB
    d = np.clip(d, -40, 60)
    fm = f[m]
    ef = np.geomspace(150, 7800, nb + 1)
    bands = []
    for i in range(nb):
        mm = (fm >= ef[i]) & (fm < ef[i + 1])
        bands.append(float(d[mm].mean()) if mm.any() else 0.0)
    bands = np.array(bands)
    pw = cur_m + 1e-12
    centroid = float((fm * pw).sum() / pw.sum())
    flat = float(np.exp(np.log(pw).mean()) / pw.mean())     # 谱平坦度：摩擦噪声高
    # 用相对比例（线性功率比），避免 dB 求和溢出
    r = cur_m / (pre_m + 1e-12)
    hf = float(r[fm >= 3500].sum() / max(r.sum(), 1e-12))
    lf = float(r[fm < 1200].sum() / max(r.sum(), 1e-12))
    return dict(bands=bands, centroid=centroid, flat=flat, hf=hf, lf=lf,
                dmax=float(d.max()), dmean=float(d.mean()))
