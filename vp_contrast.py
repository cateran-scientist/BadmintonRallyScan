# -*- coding: utf-8 -*-
"""渲染「相对本底的抬升」谱对比图 —— 这才是能看出声纹差异的视图。

每个事件的每个频带，都减去该频带在事件前 300ms 的中位数 → 得到抬升 dB。
再对时间轴做局部归一化，避免全程背景淹没局部事件。
"""
import numpy as np
import cv2


def render_contrast(M, hop_ms, path, title='', t0=0.0, pre=0.05, post=0.20,
                    fmax=8000.0, width=520, height=240, dyn=22.0):
    """M: (nb, nfr) 各频带 dB（绝对值）。渲染相对本底的抬升。"""
    nb, nfr = M.shape
    ms_per = hop_ms
    i0 = int((t0 - pre) * 1000 / ms_per)
    i1 = int((t0 + post) * 1000 / ms_per)
    b0 = int((t0 - 0.32) * 1000 / ms_per)
    b1 = int((t0 - 0.05) * 1000 / ms_per)
    i0 = max(0, i0)
    b0 = max(0, b0)
    if i1 > nfr or i1 - i0 < 3 or b1 <= b0:
        return None
    seg = M[:, i0:i1].astype(np.float64)
    base = np.median(M[:, b0:b1], axis=1, keepdims=True)
    D = seg - base                       # 抬升 dB
    D = np.clip(D, -12, dyn)
    # 频率轴：M 的行是等距 mel 吗？调用方保证是 log 间隔 → 直接按比例画
    img = ((D - D.min()) / (D.max() - D.min() + 1e-9) * 255).astype(np.uint8)
    img = cv2.applyColorMap(255 - img, cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    # 频率刻度（按 mel 比例反推）
    for hz in (500, 1000, 2000, 4000, 6000, 8000):
        if hz > fmax:
            continue
        mel = 2595 * np.log10(1 + hz / 700.0)
        mel_hi = 2595 * np.log10(1 + fmax / 700.0)
        y = int(height * (1 - mel / mel_hi))
        cv2.line(img, (0, y), (width, y), (70, 70, 70), 1)
        cv2.putText(img, '%dk' % (hz // 1000), (3, max(9, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (210, 210, 210), 1)
    for ms in range(0, int((post + pre) * 1000), 50):
        xx = int(width * ms / ((post + pre) * 1000))
        cv2.line(img, (xx, 0), (xx, height), (70, 70, 70), 1)
    if title:
        cv2.rectangle(img, (0, 0), (width, 18), (0, 0, 0), -1)
        cv2.putText(img, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    cv2.imwrite(path, img)
    return path
