# -*- coding: utf-8 -*-
"""逐拍诊断：90 个标记在检测器的 4 频段抬升口径下，各有多少 dB。
目的：确定「7dB 地板」是不是漏检主因。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _voicesig import load_audio, ROOT, STATE

PATH = r'P:\tracknet\annot.mp4'
SR, WIN, HOP = 16000, 384, 160
FPSA = SR / HOP
BANDS = [(900, 1900), (1900, 3200), (3200, 4700), (4700, 6800)]
CACHE = os.path.join(ROOT, 'sig', 'vp5_spec.npy')


def main():
    st = json.load(open(STATE, encoding='utf-8'))
    ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
    marks = np.array(sorted(ent['hits']))
    x = load_audio(PATH) * 32768.0
    spec = np.load(CACHE) if os.path.exists(CACHE) else None
    if spec is None:
        n = 1 + (len(x) - WIN) // HOP
        idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
        spec = np.abs(np.fft.rfft(x[idx] * np.hanning(WIN).astype(np.float32), axis=1)).astype(np.float32)
        np.save(CACHE, spec)
    n = spec.shape[0]
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    masks = [(f >= a) & (f < b) for a, b in BANDS]
    lv = 10 * np.log10(1 + np.stack([(spec[:, m] ** 2).mean(1) for m in masks], 1))
    tot = np.log10(1e-9 + (spec ** 2).sum(1))

    def d2_at(i):
        lo, hi = max(0, i - 9), max(1, i - 2)
        bg = np.median(lv[lo:hi], axis=0)
        return np.sort(lv[i] - bg)

    rows = []
    for m in marks:
        i1 = int((m + 0.05) * FPSA)
        i0 = max(2, int((m - 0.55) * FPSA))
        # 用总能量的起音（相对前面 70ms 中位）定位
        bg = np.median(tot[max(0, i0 - 7):i1], axis=0) if i1 > 7 else np.median(tot[:i1])
        k = i0 + int(np.argmax(tot[i0:i1] - np.median(tot[max(0, i0 - 7):max(1, i0 - 1)], axis=0)))
        d = d2_at(k)
        rows.append((m, k / FPSA - m, d[1], d[3], lv[k].max(), np.sort(lv[k] - np.median(lv[max(0, k - 9):max(1, k - 2)], axis=0))[1]))

    A = np.array([[r[2], r[3], r[4]] for r in rows])
    off = np.array([r[1] for r in rows])
    print('90 拍在检测器口径下的抬升（第 2 小的频段差，dB）')
    print('  中位 %.2f  p10 %.2f  p25 %.2f  p75 %.2f  p90 %.2f'
          % (np.median(A[:, 0]), *np.percentile(A[:, 0], [10, 25, 75, 90])))
    print('  最大频段抬升 中位 %.2f  p10 %.2f' % (np.median(A[:, 1]), np.percentile(A[:, 1], 10)))
    print('  绝对电平（最强频段）中位 %.1f dB' % np.median(A[:, 2]))
    print('  吸附偏移 中位 %+.3f p10 %+.3f p90 %+.3f' % (np.median(off), np.percentile(off, 10), np.percentile(off, 90)))
    for th in (2, 3, 4, 5, 6, 7, 8, 10):
        print('    抬升 >= %2ddB 的拍数：%3d / 90 = %.0f%%' % (th, (A[:, 0] >= th).sum(), 100 * (A[:, 0] >= th).mean()))

    # 分位数：最弱的 15 拍
    q = np.argsort(A[:, 0])
    print('\n最弱的 15 拍（时间 / 抬升 / 最大抬升 / 电平）')
    for i in q[:15]:
        print('  %7.2fs  d2=%5.2f  dmax=%5.2f  lvl=%5.1f' % (marks[i], A[i, 0], A[i, 1], A[i, 2]))

    # 全片按这个「抬升」分布，估误报
    d2_all = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - 9), max(1, i - 2)
        d2_all[i] = np.sort(lv[i] - np.median(lv[lo:hi], axis=0))[1]
    print('\n全片帧级 d2 分位：50%% %.2f  90%% %.2f  99%% %.2f  99.9%% %.2f'
          % tuple(np.percentile(d2_all, [50, 90, 99, 99.9])))
    for th in (2, 3, 4, 5, 7):
        print('  d2>=%ddB 的帧占比 %.2f%%（约 %.0f 个/秒）'
              % (th, 100 * (d2_all >= th).mean(), (d2_all >= th).sum() / 600.6))


if __name__ == '__main__':
    main()
