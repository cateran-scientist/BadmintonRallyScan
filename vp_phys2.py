# -*- coding: utf-8 -*-
"""物理判据 v3：冲击 vs 摩擦 的毫秒级硬指标。

判据一「陡升率」：冲击(拍球)是碰撞，能量在 1~3ms 内冲起几十 dB；
                 摩擦(球鞋)是渐进，能量几十毫秒慢慢爬。
判据二「多频段同时跳」：拍球时 1k~8k 多个频段在同一瞬间一起冲高；
                 球鞋摩擦只有高频动；人声只有共振峰动。
"""
import numpy as np

SR = 48000


def band_matrix(x, sr, lo=120, hi=8000, nb=26, hop_ms=2.0, win_ms=16.0):
    """返回 (nb, nfr) 的频带能量矩阵（dB）。"""
    n = len(x)
    hop = max(1, int(sr * hop_ms / 1000))
    win = max(hop, int(sr * win_ms / 1000))
    nf = 1 << int(np.ceil(np.log2(win * 2)))
    w = np.hanning(win)
    nfrm = 1 + max(0, (n - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(nfrm)[:, None]
    frames = x[idx] * w
    S = np.abs(np.fft.rfft(frames, n=nf, axis=1)).T     # (nf, nfr)
    f = np.fft.rfftfreq(nf, 1.0 / sr)
    ef = np.geomspace(lo, hi, nb + 1)
    M = np.zeros((nb, nfrm))
    for i in range(nb):
        m = (f >= ef[i]) & (f < ef[i + 1])
        if m.any():
            M[i] = S[m].sum(axis=0)
    M = 10 * np.log10(M + 1e-9)
    return M, hop, ef


def impact_scores(M, hop, sr, t0, win_ms=300.0):
    """对事件时刻 t0 计算冲击判据。"""
    nfr = M.shape[1]
    i0 = max(0, int((t0 - 0.12) * 1000 / (hop / sr * 1000)))
    i1 = min(nfr, int((t0 + win_ms / 1000) * 1000 / (hop / sr * 1000)))
    if i1 - i0 < 12:
        return None
    W = M[:, i0:i1]
    tms = (np.arange(i0, i1) * (hop / sr * 1000.0))

    # 每个频段减去它在事件前的本底（-120ms 起）
    pre_hi = max(i0, int((t0 - 0.12) * 1000 / (hop / sr * 1000)))
    base = np.median(W[:, :max(1, pre_hi - i0)], axis=1, keepdims=True)
    D = W - base                      # 每个频段的抬升 dB
    Dmax = D.max(axis=1)             # 每带最大抬升
    Dmax_t = D.argmax(axis=1)        # 达到最大抬升的时刻

    # 判据一：全频带最大抬升（宽带冲击 = 所有频段都冲高）
    broadband = float(np.percentile(Dmax, 75))
    # 判据二：多频段同时跳（同一 6ms 窗内 >=6dB 的带数）
    best_n = 0
    best_t = 0
    span = max(1, int(6.0 / (hop / sr * 1000.0)))
    for j in range(W.shape[1] - span):
        n6 = int((D[:, j:j + span].max(axis=1) >= 6.0).sum())
        if n6 > best_n:
            best_n = n6
            best_t = j
    # 判据三：抬升最集中的时刻附近，多带同时性
    pk = int(np.argmax(D.max(axis=0)))
    lo, hi = max(0, pk - span), min(W.shape[1], pk + span)
    Dpeak = D[:, lo:hi]
    multiband = int((Dpeak.max(axis=1) >= 6.0).sum())
    # 判据四：峰值处的抬升剖面（高频占多少）
    prof = Dpeak.max(axis=1)
    tot = float(prof.sum())
    hf_share = float(prof[prof > 0].sum() and (prof[13:].sum() / max(tot, 1e-9)))
    # 判据五：整体抬升的时间锐度（dB/ms）
    prof_t = D.max(axis=0)
    p = int(np.argmax(prof_t))
    # 从 10% 升到 90% 用了多少 ms
    a = prof_t[p]
    j90 = p
    while j90 > 0 and prof_t[j90] > 0.9 * a:
        j90 -= 1
    j10 = p
    while j10 > 0 and prof_t[j10] > 0.1 * a:
        j10 -= 1
    ms_per = hop / sr * 1000.0
    rise_ms = float((p - j90) * ms_per)
    fall_ms = float((max(0, len(prof_t) - 1 - p)) * ms_per)
    # 上升斜率 dB/ms（最大）
    dd = np.diff(prof_t) / ms_per
    max_slope = float(dd.max())

    return dict(broadband=broadband, multiband=multiband, best_multiband=best_n,
                rise_ms=rise_ms, max_slope=max_slope, hf_share=hf_share,
                dmax=float(Dmax.max()), dmean=float(Dmax.mean()),
                d_median=float(np.median(Dmax)),
                low_max=float(Dmax[:8].max()), mid_max=float(Dmax[8:17].max()),
                high_max=float(Dmax[17:].max()),
                n_band6=int((Dmax >= 6.0).sum()), n_band3=int((Dmax >= 3.0).sum()))
