# -*- coding: utf-8 -*-
"""v8：把「击球声纹」拆成可测的几件事，在用户标满的 0-236s 上做网格搜索。

事件定位用高频瞬态（1.9-6.8kHz），因为羽毛球击球的能量集中在 2-5kHz，
脚步/说话/人群噪声在 1.5kHz 以下。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _voicesig import auc, load_audio, ROOT, STATE

PATH = r'P:\tracknet\annot.mp4'
SR, WIN, HOP = 16000, 384, 160
FP = SR / HOP
CACHE = os.path.join(ROOT, 'sig', 'vp5_spec.npy')


def main():
    st = json.load(open(STATE, encoding='utf-8'))
    ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
    marks = np.array(sorted(ent['hits']))
    spec = np.load(CACHE)
    n = len(spec)
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    t = np.arange(n) / FP

    def bp(a, b):
        return (spec[:, (f >= a) & (f < b)] ** 2).sum(1)

    hf = 10 * np.log10(1 + bp(1900, 6800))
    lf = 10 * np.log10(1 + bp(300, 1900))
    vhf = 10 * np.log10(1 + bp(3800, 6800))
    tot = 10 * np.log10(1 + bp(100, 7500))

    def rise(v, a=3, b=12):
        """相对 [i-120ms, i-30ms] 中位的抬升"""
        k = 9
        pad = np.r_[np.full(k, v[0]), v]
        from numpy.lib.stride_tricks import sliding_window_view
        bg = np.median(sliding_window_view(pad, k)[:n], axis=1)
        return v - bg

    hr, lr, vr = rise(hf), rise(lf), rise(vhf)

    # ---------- 每拍：在 [m-0.5, m+0.05] 找 hf 最强帧 ----------
    rows = []
    for m in marks:
        i0, i1 = max(1, int((m - 0.50) * FP)), min(n - 1, int((m + 0.05) * FP))
        k = i0 + int(np.argmax(hr[i0:i1]))
        rows.append((m, k / FP - m, hr[k], vr[k], lr[k], hf[k] - lf[k], tot[k]))
    A = np.array(rows)
    print('90 拍的高频瞬态（1.9-6.8kHz 相对前 30-120ms 的抬升）')
    print('  中位 %.1f dB  p10 %.1f  p25 %.1f  p75 %.1f  p90 %.1f'
          % (np.median(A[:, 2]), *np.percentile(A[:, 2], [10, 25, 75, 90])))
    print('  3.8-6.8k 抬升 中位 %.1f dB   p10 %.1f' % (np.median(A[:, 3]), np.percentile(A[:, 3], 10)))
    print('  低频(0.3-1.9k) 抬升 中位 %.1f dB' % np.median(A[:, 4]))
    print('  高低频差（谱倾斜）中位 %.1f dB  p10 %.1f  p90 %.1f'
          % (np.median(A[:, 5]), np.percentile(A[:, 5], 10), np.percentile(A[:, 5], 90)))
    print('  定位偏移 中位 %+.3f  p10 %+.3f  p90 %+.3f'
          % (np.median(A[:, 1]), np.percentile(A[:, 1], 10), np.percentile(A[:, 1], 90)))
    for th in (3, 5, 7, 9, 12, 15):
        print('    高频抬升 >= %2ddB 的拍：%3d/90 = %.0f%%' % (th, (A[:, 2] >= th).sum(), 100 * (A[:, 2] >= th).mean()))

    # ---------- 全片事件（高频抬升的局部极大，150ms 抑制）----------
    idx = np.where((hr[1:-1] >= hr[:-2]) & (hr[1:-1] > hr[2:]) & (hr[1:-1] >= 2.0))[0] + 1
    keep, ev = np.zeros(n, bool), []
    r = int(0.15 * FP)
    for i in idx[np.argsort(-hr[idx])]:
        if keep[max(0, i - r):i + r + 1].any():
            continue
        keep[i] = True
        ev.append(int(i))
    ev = np.array(sorted(ev))
    print('\n全片高频事件（>=2dB，150ms 抑制）：%d 个，约 %.1f 个/秒' % (len(ev), len(ev) / 600.6))

    # ---------- 在标注区间内评估规则 ----------
    lo, hi = marks[0] - 1, marks[-1] + 1
    m_ev = ev[(t[ev] >= lo) & (t[ev] <= hi)]
    print('标注区间内事件 %d 个；标记 90 个' % len(m_ev))

    def score_rule(inds, th_h, th_v, th_ratio):
        ok = (hr[inds] >= th_h) & (vr[inds] >= th_v) & ((hf[inds] - lf[inds]) >= th_ratio)
        sel = t[inds][ok]
        return sel

    best = []
    for th_h in (3, 4, 5, 6, 8, 10):
        for th_v in (0, 2, 4, 6):
            for th_r in (-30, -20, -12, -6, 0, 6):
                sel = score_rule(m_ev, th_h, th_v, th_r)
                if not len(sel):
                    continue
                tp = sum(1 for m in marks if np.any((m - sel >= -0.10) & (m - sel <= 0.50)))
                prec = tp / len(sel)
                rec = tp / len(marks)
                f1 = 2 * prec * rec / (prec + rec + 1e-9)
                best.append((f1, prec, rec, th_h, th_v, th_r, len(sel)))
    print('\n阈值网格（高频抬升 / 3.8-6.8k 抬升 / 高低频差）')
    print('%-6s %-6s %-6s %6s %6s %6s %5s' % ('thH', 'thV', 'ratio', '精度', '检测率', 'F1', '事件'))
    for f1, prec, rec, a1, a2, a3, ne in sorted(best, reverse=True)[:10]:
        print('%-6d %-6d %-6d %5.0f%% %5.0f%% %5.2f %5d' % (a1, a2, a3, 100 * prec, 100 * rec, f1, ne))

    # 只看高频抬升
    print('\n只按高频抬升：')
    for th in (3, 4, 5, 6, 8, 10, 12):
        sel = t[m_ev][hr[m_ev] >= th]
        tp = sum(1 for m in marks if np.any((m - sel >= -0.10) & (m - sel <= 0.50)))
        print('  >=%2ddB  事件 %3d  检测率 %2.0f%%  精度 %2.0f%%'
              % (th, len(sel), 100 * tp / 90, 100 * tp / max(1, len(sel))))

    # 现有检测器口径对照
    print('\n对照：现有 4 频段 d2 >= 7dB 的地板在你 90 拍上只能覆盖 37%（见 _vp6）')

    # ---------- 平均谱 ----------
    pk = [int((m - 0.24) * FP) for m in marks]
    edge = [0, 300, 900, 1900, 3200, 4700, 6800, 8000]
    prof = []
    for k in pk:
        s = spec[max(0, k - 1):k + 2].mean(0) ** 2
        v = np.array([s[(f >= a) & (f < b)].sum() for a, b in zip(edge[:-1], edge[1:])])
        prof.append(v / v.sum())
    P = np.array(prof)
    print('\n90 拍平均频谱占比：' + '  '.join(
        '%s %.2f' % (nm, P[:, i].mean()) for i, nm in
        enumerate(['<300', '0.3-0.9k', '0.9-1.9k', '1.9-3.2k', '3.2-4.7k', '4.7-6.8k', '6.8-8k'])))
    np.savez(os.path.join(ROOT, 'sig', 'vp8.npz'), marks=marks, feat=A,
             ev_t=t[m_ev], ev_hr=hr[m_ev], ev_vr=vr[m_ev], ev_ratio=(hf - lf)[m_ev],
             ev_lvl=tot[m_ev], prof=P)


if __name__ == '__main__':
    main()
