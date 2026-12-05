# -*- coding: utf-8 -*-
"""画高质量时频图（48kHz，线性频率轴），用于人眼判读声纹。"""
import numpy as np
import cv2

SR = 48000


def stft(x, nfft=1024, hop=128):
    w = np.hanning(nfft)
    nfr = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    F = np.abs(np.fft.rfft(x[idx] * w, axis=1)).T
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    return f, F


def render(x, path, title='', t0=0.0, dur=0.6, fmax=8000, db_range=52, width=560):
    """画一段音频的时频图（dB），x 是 48k 单声道波形。"""
    n = int(dur * SR)
    seg = np.asarray(x[:n], dtype=np.float64)
    if len(seg) < 2048:
        seg = np.pad(seg, (0, 2048 - len(seg)))
    f, F = stft(seg)
    m = f <= fmax
    f = f[m]
    A = F[m]
    if A.size == 0:
        img = np.zeros((260, width, 3), np.uint8)
        cv2.imwrite(path, img)
        return path
    A = 20 * np.log10(A + 1e-9)
    A -= A.max()
    A = np.clip(A, -db_range, 0)
    img = ((A - A.min()) / (A.max() - A.min() + 1e-9) * 255).astype(np.uint8)
    img = cv2.applyColorMap(255 - img, cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (width, 260), interpolation=cv2.INTER_LINEAR)
    # 频率刻度
    for hz in (1000, 2000, 3000, 4000, 6000, 8000):
        if hz > fmax:
            continue
        y = int(260 * (1 - hz / fmax))
        cv2.line(img, (0, y), (width, y), (60, 60, 60), 1)
        cv2.putText(img, '%dk' % (hz // 1000), (4, max(10, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
    # 时间刻度
    for ms in range(0, int(dur * 1000), 100):
        xx = int(width * ms / (dur * 1000))
        cv2.line(img, (xx, 0), (xx, 260), (60, 60, 60), 1)
    if title:
        cv2.rectangle(img, (0, 0), (width, 20), (0, 0, 0), -1)
        cv2.putText(img, title, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.imwrite(path, img)
    return path


def render_wave(x, path, width=560, h=90, title=''):
    seg = x
    n = len(seg)
    a = seg / max(np.max(np.abs(seg)), 1e-9)
    cv = np.zeros((h, width, 3), np.uint8)
    for i in range(width):
        j = int(i * n / width)
        cv[max(0, h // 2 - int(a[j] * h * 0.48)):min(h, h // 2 + int(a[j] * h * 0.48) + 1), i] = (255, 255, 255)
    if title:
        cv2.putText(cv, title, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 220, 255), 1)
    cv2.imwrite(path, cv)
    return path
