# -*- coding: utf-8 -*-
"""v9：提取「瞬态谱」——击球帧相对前 80ms 的分频段增量（dB），
这才是不受房间底噪影响的声纹本体。同时对比真击球 / 非击球事件。"""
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
# 1/3 倍频程中心频率
FC = np.array([200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
               2500, 3150, 4000, 5000, 6300, 8000], float)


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
    tot = 10 * np.log10(1 + bp(100, 7500))

    k9 = 9
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(k9, hf[0]), hf]
    bg = np.median(sliding_window_view(pad, k9)[:n], axis=1)
    hr = hf - bg

    def band_delta(k, ref_frames=8):
        """k 帧相对前 8 帧（80ms）每个 1/3 倍频程的增量 dB"""
        cur = spec[max(0, k - 0):k + 1].mean(0) ** 2
        pre = spec[max(0, k - ref_frames):max(1, k - 2)].mean(0) ** 2
        out = []
        for fc in FC:
            lo, hi = fc / 1.122, fc * 1.122
            m = (f >= lo) & (f < hi)
            if not m.any():
                out.append(0.0)
                continue
            a = cur[m].sum() + 1e-9
            b = pre[m].sum() + 1e-9
            out.append(10 * np.log10(a / b))
        return np.array(out)

    def decay(k):
        e = spec[k] ** 2
        e = float(e.sum()) + 1e-12
        return [10 * np.log10(float((spec[min(n - 1, k + j)] ** 2).sum()) / e + 1e-12)
                for j in (1, 2, 3, 5, 8, 12)]

    # 事件
    idx = np.where((hr[1:-1] >= hr[:-2]) & (hr[1:-1] > hr[2:]) & (hr[1:-1] >= 4.0))[0] + 1
    keep, ev = np.zeros(n, bool), []
    r = int(0.15 * FP)
    for i in idx[np.argsort(-hr[idx])]:
        if keep[max(0, i - r):i + r + 1].any():
            continue
        keep[i] = True
        ev.append(int(i))
    ev = np.array(sorted(ev))
    lo, hi = marks[0] - 1, marks[-1] + 1
    ev = ev[(t[ev] >= lo) & (t[ev] <= hi)]
    print('标注区间内高频事件 %d 个' % len(ev))

    is_tp = np.array([np.any((marks - t[i] >= -0.10) & (marks - t[i] <= 0.50)) for i in ev])
    print('  匹配到标记 %d 个（真击球），未匹配 %d 个（干扰）' % (is_tp.sum(), (~is_tp).sum()))

    TP, FP_ = ev[is_tp], ev[~is_tp]
    dp = np.array([band_delta(int(k)) for k in TP])
    dn = np.array([band_delta(int(k)) for k in FP_])
    print('\n瞬态谱（相对前 80ms 的增量，dB）')
    print('%7s %8s %8s %7s' % ('中心Hz', '真击球', '干扰', '差值'))
    for i, fc in enumerate(FC):
        print('%7.0f %8.1f %8.1f %+7.1f' % (fc, dp[:, i].mean(), dn[:, i].mean(), dp[:, i].mean() - dn[:, i].mean()))

    print('\n衰减（相对峰值 dB）')
    ddp = np.array([decay(int(k)) for k in TP]).mean(0)
    ddn = np.array([decay(int(k)) for k in FP_]).mean(0)
    for i, j in enumerate((1, 2, 3, 5, 8, 12)):
        print('  +%2dms  真 %+5.1f   干扰 %+5.1f' % (j * 10, ddp[i], ddn[i]))

    print('\n电平与倾斜')
    for nm, arr in (('真击球', TP), ('干扰', FP_)):
        print('  %s: 总电平 中位 %.1f dB  高频抬升 中位 %.1f  p10 %.1f  p90 %.1f'
              % (nm, np.median(tot[arr]), np.median(hr[arr]),
                 np.percentile(hr[arr], 10), np.percentile(hr[arr], 90)))
    print('  高低频差（1.9-6.8k 减 0.3-1.9k）：真 %.1f dB，干扰 %.1f dB，AUC %.2f'
          % (np.median((hf - lf)[TP]), np.median((hf - lf)[FP_]),
             auc((hf - lf)[TP], (hf - lf)[FP_])))

    # 用瞬态谱做模板相似度
    T = dp.mean(0)
    T = T - T.mean()
    sim = []
    for k in ev:
        v = band_delta(int(k))
        v = v - v.mean()
        sim.append(float(v @ T / (np.linalg.norm(v) * np.linalg.norm(T) + 1e-9)))
    sim = np.array(sim)
    print('\n与「平均瞬态谱」的余弦相似度：真 %.2f  干扰 %.2f  AUC %.2f'
          % (np.median(sim[is_tp]), np.median(sim[~is_tp]), auc(sim[is_tp], sim[~is_tp])))

    # 事件的时间分布：是否落在回合之间
    gap = np.diff(marks)
    print('\n你的标记间隔：中位 %.2fs，>4.6s 的断点数 %d' % (np.median(gap), (gap > 4.6).sum()))
    # 回合内/外的干扰事件
    spans, s0 = [], marks[0]
    for i, d in enumerate(gap):
        if d > 4.6:
            spans.append((s0, marks[i]))
            s0 = marks[i + 1]
    spans.append((s0, marks[-1]))
    print('  你的 90 拍构成 %d 个回合，覆盖 %.0fs' % (len(spans), sum(b - a for a, b in spans)))
    inf = np.array([any(a - 0.5 <= t[k] <= b + 0.5 for a, b in spans) for k in FP_])
    print('  干扰事件中落在回合内的 %d 个（%.0f%%），回合外的 %d 个'
          % (inf.sum(), 100 * inf.mean(), (~inf).sum()))
    print('  回合内干扰的电平 中位 %.1f dB；回合外 %.1f dB'
          % (np.median(tot[FP_[inf]]), np.median(tot[FP_[~inf]])))
    print('  真击球电平 中位 %.1f dB' % np.median(tot[TP]))

    np.savez(os.path.join(ROOT, 'sig', 'vp9.npz'), fc=FC, dp=dp, dn=dn,
             ddp=ddp, ddn=ddn, sim=sim, is_tp=is_tp,
             tp_t=t[TP], fp_t=t[FP_], tp_lvl=tot[TP], fp_lvl=tot[FP_],
             tp_hr=hr[TP], fp_hr=hr[FP_], spans=np.array(spans))


if __name__ == '__main__':
    main()
