# -*- coding: utf-8 -*-
"""打印几拍附近的能量时间序列，确认「抬升小」是击球弱还是背景窗选择的锅。"""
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
    marks = sorted(ent['hits'])
    spec = np.load(CACHE)
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    masks = [(f >= a) & (f < b) for a, b in BANDS]
    lv = 10 * np.log10(1 + np.stack([(spec[:, m] ** 2).mean(1) for m in masks], 1))
    p = np.stack([(spec[:, (f >= a) & (f < b)] ** 2).sum(1) for a, b in
                  ((0, 300), (300, 900), (900, 1900), (1900, 3200), (3200, 4700), (4700, 6800))], 1)

    for m in (92.22, 97.47, 191.51, 152.68, 7.13, 210.45):
        j = int(np.argmin(np.abs(np.array(marks) - m)))
        m = marks[j]
        c = int(m * FPSA)
        print('\n=== %.2fs（第 %d 拍）===' % (m, j + 1))
        print('  偏移  总能量dB  0.9-1.9k  1.9-3.2k  3.2-4.7k  4.7-6.8k')
        for k in range(c - 12, c + 4):
            if k < 1 or k >= len(lv):
                continue
            tag = ' <<' if k == c else ''
            print('  %+.2f  %7.1f  %8.1f  %8.1f  %8.1f  %8.1f%s'
                  % ((k / FPSA - m), 10 * np.log10(1 + p[k, :].sum()),
                     lv[k, 0], lv[k, 1], lv[k, 2], lv[k, 3], tag))


if __name__ == '__main__':
    main()
