# -*- coding: utf-8 -*-
"""物理特征 v2：冲击(impact) vs 摩擦(friction) vs 落地(thud) 的毫秒级判据。

核心物理：
  球拍击球 = 碰撞冲击 → 波形有近不连续点，峰度/波峰因数高，高频能量瞬时冲起后 10~30ms 内衰减
  球鞋摩擦 = 摩擦噪声 → 能量缓慢爬升并持续，谱平坦（白噪），无冲击结构
  球落地   = 闷响 → 低频(100~600Hz)相对能量更高，衰减慢
"""
import numpy as np

SR = 48000


def band_env(x, sr, lo, hi, hop_ms=1.0, win_ms=4.0):
    """用 FFT 滤波近似取频段能量包络（1ms 步长）。"""
    n = len(x)
    hop = max(1, int(sr * hop_ms / 1000))
    win = max(hop, int(sr * win_ms / 1000))
    nf = 1 << int(np.ceil(np.log2(win * 2)))
    w = np.hanning(win)
    nfrm = 1 + (n - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(nfrm)[:, None]
    frames = x[idx] * w
    S = np.abs(np.fft.rfft(frames, n=nf, axis=1))
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    m = (f >= lo) & (f < hi)
    e = S[:, m].sum(axis=1)
    e = np.pad(e, (0, max(0, n // hop - len(e))), mode='constant')
    return e[:max(1, n // hop)], hop


def impact_features(x, sr, t0):
    """一个事件点的物理特征（只用该点前后 260ms 音频）。"""
    i0 = max(0, int((t0 - 0.10) * sr))
    i1 = min(len(x), int((t0 + 0.16) * sr))
    seg = x[i0:i1].astype(np.float64)
    if len(seg) < sr // 50:
        return None
    # 波形级：在事件点附近找峰
    pk_local = int(np.argmax(np.abs(seg)))
    # 但峰可能在别处；用 30ms 内最大绝对值定位真正的冲击点
    w0 = int(0.030 * sr)
    seg30 = seg[:w0] if len(seg) >= w0 else seg
    amp = float(np.max(np.abs(seg30)))
    if amp < 1e-5:
        return None
    pk = int(np.argmax(np.abs(seg30)))
    # 原始波形冲击结构：10ms 窗的峰度 + 波峰因数
    w10 = int(0.010 * sr)
    wnd = seg[pk:pk + w10]
    if len(wnd) < w10:
        wnd = np.pad(wnd, (0, w10 - len(wnd)))
    r = wnd - wnd.mean()
    rms = np.sqrt(np.mean(r ** 2)) + 1e-12
    crest = float(np.max(np.abs(r)) / rms)
    kurt = float(np.mean(r ** 4) / (rms ** 4))          # 高斯=3，冲击远大于3
    zcr = float(np.mean(np.abs(np.diff(np.sign(wnd))) > 0)) * sr / 2

    # 高频包络的上升/衰减
    e, hop = band_env(seg, sr, 3000, 8000)
    if len(e) < 30:
        return None
    ip = int(np.argmax(e[:max(1, int(0.05 * 1000))]))
    a = float(e[ip])
    if a < 1e-9:
        return None
    def back(fr):
        for j in range(ip, -1, -1):
            if e[j] <= a * fr:
                return j
        return 0
    def fwd(fr):
        for j in range(ip, len(e)):
            if e[j] <= a * fr:
                return j
        return len(e) - 1
    hf_rise = float((back(0.9) - back(0.1)) * hop / sr * 1000.0)
    hf_decay = float((fwd(0.1) - ip) * hop / sr * 1000.0)   # 峰 -> 掉到 10%
    hf_sustain = float((fwd(0.2) - ip) * hop / sr * 1000.0)

    # 低频包络（落地闷响）
    el, _ = band_env(seg, sr, 100, 700)
    lp = int(np.argmax(el[:max(1, int(0.05 * 1000))]))
    la = float(el[lp]) + 1e-9
    low_ratio = float(el[lp] / max(np.mean(el), 1e-9))

    # 全频带谱平坦度（冲击时谱不平坦）
    w = np.hanning(len(seg))
    S = np.abs(np.fft.rfft(seg * w)) ** 2
    fq = np.fft.rfftfreq(len(seg), 1.0 / sr)
    mm = (fq >= 300) & (fq < 8000)
    pw = S[mm] + 1e-14
    flat = float(np.exp(np.log(pw).mean()) / pw.mean())
    centroid = float((fq[mm] * pw).sum() / pw.sum())

    return dict(kurt=kurt, crest=crest, zcr=zcr, hf_rise=hf_rise, hf_decay=hf_decay,
                hf_sustain=hf_sustain, low_ratio=low_ratio, flat=flat, centroid=centroid,
                amp=amp)
