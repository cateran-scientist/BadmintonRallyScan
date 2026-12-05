# -*- coding: utf-8 -*-
"""声纹 v8：干净段上的完整标注学习问题。

前提（用户确认）：
  0~170s 内音频事件只有四类 —— 本场地击球、球落地、球鞋摩擦、人声
  且没有任何漏标的击球声
  → 所以「非击球、非落地」的全部事件都是真负样本，标注是完整的

做法：
  1) 严格候选检测（宽带通量峰 + 能量门限），把噪声抖动挡掉
  2) 提取物理特征：冲击性 / 谐波性(人声) / 频谱平衡 / 噪声性
  3) 留一交叉验证的逻辑回归，给出真实的 检测率 / 误报 曲线
"""
import numpy as np

SR = 48000


# ---------------- 特征提取 ----------------
def logmel(x, sr, nfft=1024, hop=96, nmel=40, lo=150, hi=8000):
    mel = lambda x: 2595 * np.log10(1 + x / 700.0)
    imel = lambda x: 700 * (10 ** (x / 2595.0) - 1)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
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
    n = len(x)
    nfrm = 1 + max(0, (n - nfft) // hop)
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfrm)[:, None]
    frames = x[idx].astype(np.float64) * np.hanning(nfft)
    S = np.abs(np.fft.rfft(frames, axis=1)).T ** 2
    return 10 * np.log10(fb @ S + 1e-9), hop, fb, f


def flux_of(L):
    d = np.diff(L, axis=1)
    d[d < 0] = 0.0
    return d.sum(axis=0)


def peak_pick(flux, hop, sr, k, bg_ms=300, min_gap_ms=70):
    from numpy.lib.stride_tricks import sliding_window_view
    W = max(3, int(bg_ms / (hop / sr * 1000)))
    bg = np.median(sliding_window_view(flux, W), axis=1)
    bg = np.concatenate([np.full(W // 2, bg[0]), bg, np.full(W // 2, bg[-1])])[:len(flux)]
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


def event_feats(x, sr, t0, L, hop, fb, f):
    """事件点前后 220ms 的物理特征。"""
    ms_per = hop / sr * 1000.0
    i0 = int((t0 - 0.030) * 1000 / ms_per)
    nfr = int(220.0 / ms_per)
    if i0 < 0 or i0 + nfr > L.shape[1]:
        return None
    seg = L[:, i0:i0 + nfr].astype(np.float64)
    base = np.median(L[:, max(0, i0 - int(150 / ms_per)):i0], axis=1, keepdims=True)
    D = seg - base                       # 抬升 dB
    D = np.clip(D, -10, 45)

    # 频带中心频率
    fc = fb @ f / np.maximum(fb.sum(axis=1), 1e-9)
    hi_m = fc > 2500
    mid_m = (fc > 700) & (fc <= 2500)
    lo_m = fc <= 700

    prof = D.max(axis=1)                 # 每带最大抬升
    # 峰值时刻（用总抬升剖面）
    tot_t = D.sum(axis=0)
    p = int(np.argmax(tot_t))
    n8 = max(1, int(8.0 / ms_per))
    n30 = max(1, int(30.0 / ms_per))
    n100 = max(1, int(100.0 / ms_per))

    head = D[:, p:p + n8]
    imp_all = float(tot_t[p:p + n30].sum() / max(tot_t[p:p + n100].sum(), 1e-9))
    imp_hi = float(D[hi_m, p:p + n30].sum() / max(D[hi_m, p:p + n100].sum(), 1e-9))
    imp_mid = float(D[mid_m, p:p + n30].sum() / max(D[mid_m, p:p + n100].sum(), 1e-9))
    imp_lo = float(D[lo_m, p:p + n30].sum() / max(D[lo_m, p:p + n100].sum(), 1e-9))

    # 谱形：峰附近 8ms 的能量分布
    hw = D[:, p:p + n8].sum(axis=1) + 1e-9
    pw = hw / hw.sum()
    centroid = float((fc * pw).sum())
    flat = float(np.exp(np.log(hw).mean()) / hw.mean())
    hf_share = float(pw[hi_m].sum())
    lo_share = float(pw[lo_m].sum())

    # 上升沿（用总抬升剖面，8ms 分辨率）
    e = tot_t[p:].copy()
    a = e.max()
    j90 = 0
    while j90 < len(e) and e[j90] > 0.9 * a:
        j90 += 1
    j10 = j90
    while j10 < len(e) and e[j10] > 0.1 * a:
        j10 += 1
    rise_ms = (j10 - j90) * ms_per
    # 上升斜率
    db = 20 * np.log10(e[:max(2, j10 + 1)] + 1e-9)
    slope = np.diff(db) / ms_per if len(db) > 1 else np.array([0.0])
    max_slope = float(slope.max()) if len(slope) else 0.0

    # 谐波性（人声判据）：自相关峰
    i0w = int((t0 - 0.005) * sr)
    i1w = int((t0 + 0.085) * sr)
    w = x[i0w:i1w]
    if len(w) < 2048:
        return None
    w = w - w.mean()
    ac = np.correlate(w, w, mode='full')[len(w) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo_lag = int(sr / 350.0)     # 350Hz -> 最短周期
    hi_lag = int(sr / 70.0)      # 70Hz  -> 最长周期
    seg = ac[lo_lag:min(hi_lag, len(ac))]
    harm = float(seg.max()) if len(seg) else 0.0

    return dict(imp_all=imp_all, imp_hi=imp_hi, imp_mid=imp_mid, imp_lo=imp_lo,
                centroid=centroid, flat=flat, hf_share=hf_share, lo_share=lo_share,
                rise_ms=rise_ms, max_slope=max_slope, harm=harm,
                peak_d=float(D.max()), peak_t=float(D[:, p:p + n8].max()),
                n_band8=int((prof >= 8).sum()), n_band4=int((prof >= 4).sum()))


FEATS = ['imp_all', 'imp_hi', 'imp_mid', 'imp_lo', 'centroid', 'flat',
         'hf_share', 'lo_share', 'rise_ms', 'max_slope', 'harm',
         'peak_d', 'peak_t', 'n_band8', 'n_band4']


# ---------------- 逻辑回归（numpy 手写） ----------------
def fit_logreg(X, y, l2=1.0, iters=400, lr=0.5):
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    w = np.zeros(d + 1)
    for _ in range(iters):
        z = Xb @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (p - y) / n
        g[:d] += l2 * w[:d] / n
        h = (Xb * (p * (1 - p))[:, None]).T @ Xb / n
        h[np.arange(d), np.arange(d)] += l2 / n
        try:
            step = np.linalg.solve(h + 1e-6 * np.eye(d + 1), g)
        except np.linalg.LinAlgError:
            step = g * lr
        w -= step
    return w


def predict(X, w):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
