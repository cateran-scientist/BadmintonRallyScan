# -*- coding: utf-8 -*-
"""声纹 v5：频谱流起音 + 冲击能量占比。

物理判据（全部只用音频）：
  拍球 = 碰撞冲击 → 事件能量高度集中在最初 10~20ms，之后迅速衰减；
  球鞋摩擦 = 渐进噪声 → 能量摊在 50~150ms；
  球落地 = 闷响 → 低频(150~700Hz)相对占比明显更高，衰减慢；
  人声 = 有基频的谐波结构，谱不平坦。
"""
import numpy as np

SR = 48000
NFFT = 1024
HOP = 96            # 2ms
NMEL = 48
LO, HI = 150.0, 8000.0


def _mel_fb(nmel=NMEL, sr=SR, nfft=NFFT, lo=LO, hi=HI):
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    mel = lambda x: 2595 * np.log10(1 + x / 700.0)
    imel = lambda x: 700 * (10 ** (x / 2595.0) - 1)
    ms = np.linspace(mel(lo), mel(hi), nmel + 2)
    hz = imel(ms)
    fb = np.zeros((nmel, len(f)))
    for i in range(nmel):
        l, c, r = hz[i], hz[i + 1], hz[i + 2]
        ml = (f >= l) & (f < c)
        mr = (f >= c) & (f <= r)
        if ml.any():
            fb[i, ml] = (f[ml] - l) / max(c - l, 1e-9)
        if mr.any():
            fb[i, mr] = (r - f[mr]) / max(r - c, 1e-9)
    return fb


FB = _mel_fb()


def logmel(x, sr=SR):
    n = len(x)
    nfrm = 1 + max(0, (n - NFFT) // HOP)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nfrm)[:, None]
    frames = x[idx].astype(np.float64) * np.hanning(NFFT)
    S = np.abs(np.fft.rfft(frames, axis=1)).T ** 2
    return 10 * np.log10(FB @ S + 1e-9), HOP


def spectral_flux(L):
    """频谱流（半波整流，mel 域）。"""
    d = np.diff(L, axis=1)
    d[d < 0] = 0.0
    return d.sum(axis=0)


def peak_pick(flux, hop, sr, k=1.6, bg_ms=260, min_gap_ms=70):
    """自适应中位数背景 + 局部极大 + 最小间隔。"""
    W = max(3, int(bg_ms / (hop / sr * 1000)))
    if len(flux) > W:
        from numpy.lib.stride_tricks import sliding_window_view
        bg = np.median(sliding_window_view(flux, W), axis=1)
        bg = np.concatenate([np.full(W // 2, bg[0]), bg, np.full(W // 2, bg[-1])])
    else:
        bg = np.full(len(flux), np.median(flux))
    bg = bg[:len(flux)] if len(bg) > len(flux) else np.pad(bg, (0, len(flux) - len(bg)),
                                                        mode='edge')
    s = flux - k * bg
    s[s < 0] = 0.0
    gap = max(1, int(min_gap_ms / (hop / sr * 1000)))
    peaks = []
    i = 0
    while i < len(s):
        if s[i] > 0:
            j = i
            while j + 1 < len(s) and s[j + 1] >= s[j]:
                j += 1
            peaks.append(i)
            i = j + 1
        else:
            i += 1
    merged = []
    for p in peaks:
        if merged and (p - merged[-1]) < gap:
            if s[p] > s[merged[-1]]:
                merged[-1] = p
        else:
            merged.append(p)
    return np.array(merged, dtype=int), s


def impulse_features(x, sr, t0):
    """冲击 vs 摩擦 的硬判据（在事件点前后取窗）。"""
    ms = HOP / sr * 1000.0
    i0 = int((t0 - 0.020) * 1000 / ms)
    # 窗长 130ms
    nfr = int(130.0 / ms)
    if i0 < 0 or i0 + nfr * HOP + NFFT > len(x):
        return None
    xw = x[i0:i0 + nfr * HOP + NFFT].astype(np.float64)
    nf = 1 << int(np.ceil(np.log2(NFFT * 2)))
    w = np.hanning(NFFT)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
    S = np.abs(np.fft.rfft(xw[idx] * w, n=nf, axis=1)).T ** 2
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    fb = FB
    B = fb @ S                      # (nmel, nfr) 功率
    tot = B.sum(axis=0) + 1e-12

    # 各 mel 带的频率中心
    fc = fb @ f / np.maximum(fb.sum(axis=1), 1e-9)
    hi_mel = fc > 2500.0
    lo_mel = fc < 700.0

    def band_energy(mask):
        return (B[mask].sum(axis=0) + 1e-12)

    # 冲击能量占比：前 12ms 能量 / 整个 130ms 能量
    n12 = max(1, int(12.0 / ms))
    e_all = tot
    e_head = tot[:n12].sum()
    ratio = float(e_head / max(e_all, 1e-12))
    # 高频带上的同样指标
    bh = band_energy(hi_mel)
    ratio_hf = float(bh[:n12].sum() / max(bh.sum(), 1e-12))
    # 低频带能量占比
    bl = band_energy(lo_mel)
    low_frac = float(bl[:max(1, int(25.0 / ms))].sum() / max(bl.sum(), 1e-12))
    low_frac_all = float(bl.sum() / max(B.sum(), 1e-12))
    # 头 8ms 的谱形
    head = B[:, :max(1, int(8.0 / ms))].sum(axis=1) + 1e-12
    flat_head = float(np.exp(np.log(head).mean()) / head.mean())
    pw = head / head.sum()
    centroid_head = float((fc * pw).sum())
    # 头 8ms 里高频占比
    hf_head = float(head[hi_mel].sum() / head.sum())
    # 上升速率：能量包络的 dB/ms
    env = 10 * np.log10(tot + 1e-12)
    p = int(np.argmax(env))
    lo10 = p
    while lo10 > 0 and env[lo10] > env[p] - 10:
        lo10 -= 1
    attack_ms = float((p - lo10) * ms)
    # 衰减：峰后降到 -10dB
    q = p
    while q < len(env) - 1 and env[q] > env[p] - 10:
        q += 1
    decay_ms = float((q - p) * ms)
    # 持续时间：高于 峰-15dB
    thr = env[p] - 15
    r = p
    while r > 0 and env[r] > thr:
        r -= 1
    s2 = p
    while s2 < len(env) - 1 and env[s2] > thr:
        s2 += 1
    dur_ms = float((s2 - r) * ms)

    return dict(imp_ratio=ratio, imp_ratio_hf=ratio_hf, low_frac=low_frac,
                low_frac_all=low_frac_all, flat_head=flat_head,
                centroid_head=centroid_head, hf_head=hf_head,
                attack_ms=attack_ms, decay_ms=decay_ms, dur_ms=dur_ms,
                peak_db=float(env[p]))
