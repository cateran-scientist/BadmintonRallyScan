# -*- coding: utf-8 -*-
"""v10：为什么「4 频段抬升取第 2 小 > 7dB」会漏掉大半击球。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _voicesig import ROOT, STATE

CACHE = os.path.join(ROOT, 'sig', 'vp5_spec.npy')
SR, WIN, HOP = 16000, 384, 160
FP = SR / HOP
BANDS = [(900, 1900), (1900, 3200), (3200, 4700), (4700, 6800)]


def main():
    st = json.load(open(STATE, encoding='utf-8'))
    ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
    marks = np.array(sorted(ent['hits']))
    spec = np.load(CACHE)
    n = len(spec)
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    lv = 10 * np.log10(1 + np.stack([(spec[:, (f >= a) & (f < b)] ** 2).mean(1) for a, b in BANDS], 1))
    hf = 10 * np.log10(1 + (spec[:, (f >= 1900) & (f < 6800)] ** 2).sum(1))

    k9 = 9
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(k9, hf[0]), hf]
    hr = hf - np.median(sliding_window_view(pad, k9)[:n], axis=1)

    D = []
    for m in marks:
        i0, i1 = max(1, int((m - 0.50) * FP)), min(n - 1, int((m + 0.05) * FP))
        k = i0 + int(np.argmax(hr[i0:i1]))
        bg = np.median(lv[max(0, k - 9):max(1, k - 2)], axis=0)
        D.append(lv[k] - bg)
    D = np.array(D)
    names = ['0.9-1.9k', '1.9-3.2k', '3.2-4.7k', '4.7-6.8k']
    print('90 拍：各频段相对 20-70ms 前的抬升（dB）')
    for j, nm in enumerate(names):
        print('  %-9s 中位 %5.1f  p25 %5.1f  p75 %5.1f   >=7dB 的拍 %2.0f%%'
              % (nm, np.median(D[:, j]), np.percentile(D[:, j], 25), np.percentile(D[:, j], 75),
                 100 * (D[:, j] >= 7).mean()))

    stats = {
        '第 2 小（现有判据）': np.sort(D, axis=1)[:, 1],
        '四频段中位': np.median(D, axis=1),
        '第 2 大': np.sort(D, axis=1)[:, 2],
        '最大': D.max(axis=1),
        '后两段平均': D[:, 2:].mean(axis=1),
    }
    print('\n不同统计量下，抬升 >= 7dB 的覆盖率')
    for nm, v in stats.items():
        print('  %-14s 中位 %5.1f   >=7dB 覆盖 %3.0f%%' % (nm, np.median(v), 100 * (v >= 7).mean()))

    print('\n结论：低频两段常被现场人声/脚步垫高，抬升很小；')
    print('      取「第 2 小」等于用最差的那一段做判据，所以 63% 的真击球被挡在 7dB 门外。')


if __name__ == '__main__':
    main()
