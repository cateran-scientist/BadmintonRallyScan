# -*- coding: utf-8 -*-
"""音频/运动指标与人工标注的相关性分析"""
import csv

import numpy as np

MANUAL = r'P:\tracknet\sig\manual.csv'
AUDIO = r'P:\tracknet\sig\audio_hits.csv'
ACT = r'P:\tracknet\out10m\activity.csv'


def load_manual(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    return [(float(r['start_s']), float(r['end_s'])) for r in rows]


def load_hits(path):
    rows = list(csv.DictReader(open(path)))
    return np.array([(float(r['t']), float(r['strength'])) for r in rows])


def load_act(path):
    rows = list(csv.DictReader(open(path)))
    t = np.array([float(r['t_rel']) for r in rows])
    a = np.array([float(r['act']) for r in rows])
    return t, a


def main():
    manual = load_manual(MANUAL)
    hits = load_hits(AUDIO)
    ht, hs = hits[:, 0], hits[:, 1]
    at, aa = load_act(ACT)
    dur = max(manual[-1][1], at[-1]) + 0.1

    inside = np.zeros(int(dur * 10) + 1, bool)
    for s, e in manual:
        inside[int(s * 10):int(e * 10) + 1] = True
    covered = inside.sum() / 10.0
    print('人工回合 %d 个，覆盖 %.1fs (%.1f%%)，空白 %.1fs' %
          (len(manual), covered, 100 * covered / dur, dur - covered))

    hit_in = np.array([inside[min(len(inside) - 1, int(t * 10))] for t in ht])
    print('\n[击球候选] 总 %d，回合内 %d (%.0f/min)，空白 %d (%.0f/min)' %
          (len(ht), hit_in.sum(), hit_in.sum() / covered * 60,
           (~hit_in).sum(), (~hit_in).sum() / (dur - covered) * 60))
    print('强度: 回合内 p25/p50/p75 = %.2f/%.2f/%.2f' % tuple(np.percentile(hs[hit_in], [25, 50, 75])))
    print('      空白 p25/p50/p75 = %.2f/%.2f/%.2f' % tuple(np.percentile(hs[~hit_in], [25, 50, 75])))

    print('\n[运动量] 回合内均值 %.4f  空白均值 %.4f' % (
        aa[inside[:len(aa)]].mean(), aa[~inside[:len(aa)]].mean()))

    print('\n[每个回合]')
    print(' #  dur   hits  hit/s  运动   首个击球-开始  最后击球-结束  开始前最近击球  结束后最近击球')
    for i, (s, e) in enumerate(manual, 1):
        sel = (ht >= s) & (ht <= e)
        n = int(sel.sum())
        m = aa[int(s * 10):int(e * 10) + 1]
        first = ht[sel][0] - s if n else np.nan
        last = ht[sel][-1] - e if n else np.nan
        before = s - ht[ht < s][-1] if np.any(ht < s) else np.nan
        after = ht[ht > e][0] - e if np.any(ht > e) else np.nan
        print('%2d %6.2f  %3d  %5.2f  %.4f   %+6.2f        %+6.2f        %5.2f          %5.2f' %
              (i, e - s, n, n / (e - s), m.mean() if len(m) else 0, first, last, before, after))

    # 空白期内击球间隔 vs 回合内
    def gaps(sel):
        t = ht[sel]
        return np.diff(t)
    gin = np.concatenate([gaps((ht >= s) & (ht <= e)) for s, e in manual])
    print('\n回合内击球间隔: p50=%.2fs p75=%.2fs p90=%.2fs max=%.2fs' %
          tuple(np.percentile(gin, [50, 75, 90, 100])))

    # 滑窗击球密度与运动量的可分性（1s / 2s / 3s 窗口）
    for win in (1.0, 2.0, 3.0, 4.0):
        grid = np.arange(0, dur, 0.1)
        dens = np.array([np.sum(np.abs(ht - t) <= win) / (2 * win) for t in grid])
        lab = np.array([inside[min(len(inside) - 1, int(t * 10))] for t in grid])
        # 简单阈值扫描最优 F1（仅作可分性参考）
        best = (0, None, None)
        for thr in np.arange(0.05, 0.65, 0.05):
            pred = dens >= thr
            tp = np.sum(pred & lab)
            fp = np.sum(pred & ~lab)
            fn = np.sum(~pred & lab)
            f1 = 2 * tp / max(1e-9, 2 * tp + fp + fn)
            if f1 > best[0]:
                best = (f1, thr, (tp, fp, fn))
        print('窗口±%.1fs 密度可分性: 最优 F1=%.3f @ %.2f 次/秒 (tp=%d fp=%d fn=%d帧)' %
              (win, best[0], best[1], *best[2]))


if __name__ == '__main__':
    main()
