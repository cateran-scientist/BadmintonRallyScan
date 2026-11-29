# -*- coding: utf-8 -*-
"""声纹分析 v3：负样本 = 标注区间内「听得见但没有被标成击球」的声音事件。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _voicesig import (Sig, auc, load_audio, logistic_fit, loo_auc, spectrum,
                       FPS, HOP, KEYS, ROOT, SR, STATE, WIN)

PATH = r'P:\tracknet\annot.mp4'
CACHE = os.path.join(ROOT, 'sig', 'voicesig_spec.npy')


def smooth(v, k=5):
    """居中滑动均值（k 帧，4ms/帧）"""
    if k <= 1:
        return v
    pad = np.r_[np.full(k // 2, v[0]), v, np.full(k - 1 - k // 2, v[-1])]
    c = np.cumsum(np.r_[0.0, pad])
    return ((c[k:] - c[:-k]) / k)[:len(v)]


def events(score, env, gap=0.15, lvl_min=-32.0):
    """平滑后取局部极大，邻域抑制，返回 (索引数组, 电平数组)"""
    s = smooth(score, 5)
    idx = np.where((s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:]))[0] + 1
    order = idx[np.argsort(-s[idx])]
    keep = np.zeros(len(s), bool)
    out = []
    r = int(gap * FPS)
    for i in order:
        if keep[max(0, i - r):i + r + 1].any():
            continue
        keep[i] = True
        out.append(int(i))
    out.sort()
    lv = np.array([20 * np.log10(np.sqrt(env[i] / (WIN / 2)) + 1e-9) for i in out])
    sel = lv > lvl_min
    return np.array(out)[sel], lv[sel]


def band_profile(S, k, edges):
    s = S.spec[max(0, k - 1):k + 2].mean(axis=0) ** 2
    f = S.f
    v = np.array([float(s[(f >= a) & (f < b)].sum()) for a, b in zip(edges[:-1], edges[1:])])
    return v / (v.sum() + 1e-12)


def decay_db(S, k, ms=(4, 8, 16, 32, 64, 128, 256)):
    e = float(S.env[k]) + 1e-12
    return [10 * np.log10(float(S.env[min(S.n - 1, k + int(m / 1000 * FPS))]) / e + 1e-12) for m in ms]


def main():
    st = json.load(open(STATE, encoding='utf-8'))
    ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
    marks = sorted(ent['hits'])
    auto_hits = sorted([h[0] if isinstance(h, list) else h for h in (ent.get('auto_hits') or [])])
    print('标记 %d 个，%.2f-%.2f' % (len(marks), marks[0], marks[-1]))

    x = load_audio(PATH)
    spec = np.load(CACHE) if os.path.exists(CACHE) else spectrum(x)
    S = Sig(spec, x)
    score = S.onset()
    mk = np.array(marks)

    # ---- 标记 vs 起音 ----
    deltas = []
    for t in marks:
        i0, i1 = int((t - 0.60) * FPS), int((t + 0.12) * FPS)
        k = i0 + int(np.argmax(score[i0:i1]))
        deltas.append(t - k / FPS)
    deltas = np.array(deltas)
    print('[1] 标记-起音 偏差：中位 %+.3f  均值 %+.3f  p10 %+.3f  p90 %+.3f'
          % (np.median(deltas), deltas.mean(), np.percentile(deltas, 10), np.percentile(deltas, 90)))

    # ---- 事件 ----
    ev, lv = events(score, S.env)
    print('[2] 标注区间内听得见的事件（>%d dB，间隔>150ms）：%d 个 / %.0fs'
          % (-32, ((ev / FPS >= marks[0] - 1) & (ev / FPS <= marks[-1] + 1)).sum(), marks[-1] - marks[0]))
    pos_k, neg_k = [], []
    for i, k in enumerate(ev):
        t = k / FPS
        if not (marks[0] - 1 <= t <= marks[-1] + 1):
            continue
        if np.abs(mk - t).min() < 0.36:
            pos_k.append(int(k))
        else:
            neg_k.append(int(k))
    print('    正 %d  负 %d' % (len(pos_k), len(neg_k)))
    fp = [S.feats(k) for k in pos_k]
    fn = [S.feats(k) for k in neg_k]

    print('\n[3] 单特征（|AUC-.5| 排序）')
    print('%-9s %10s %10s %7s' % ('特征', '击球中位', '非击球中位', 'AUC'))
    rows = []
    for k in KEYS:
        a = np.array([f[k] for f in fp])
        b = np.array([f[k] for f in fn])
        au = auc(a, b)
        rows.append((abs(au - .5), k, np.median(a), np.median(b), au, np.percentile(a, 10), np.percentile(a, 90)))
    for _, k, ma, mb, au, p10, p90 in sorted(rows, reverse=True):
        print('%-9s %10.3f %10.3f %7.3f   （击球 p10-p90: %.2f-%.2f）' % (k, ma, mb, au, p10, p90))

    edges = [0, 300, 900, 1900, 3200, 4700, 6800, 8000]
    names = ['<300', '300-900', '0.9-1.9k', '1.9-3.2k', '3.2-4.7k', '4.7-6.8k', '6.8-8k']
    P = np.array([band_profile(S, k, edges) for k in pos_k])
    N = np.array([band_profile(S, k, edges) for k in neg_k])
    print('\n[4] 频段能量占比')
    print('%-10s %8s %8s' % ('频段', '击球', '非击球'))
    for i, nm in enumerate(names):
        print('%-10s %8.3f %8.3f' % (nm, P[:, i].mean(), N[:, i].mean()))
    print('    击球: <2k %.0f%%  2-4.7k %.0f%%  >4.7k %.0f%%'
          % (100 * P[:, :3].sum(1).mean(), 100 * P[:, 3:5].sum(1).mean(), 100 * P[:, 5:].sum(1).mean()))
    print('    非击球: <2k %.0f%%  2-4.7k %.0f%%  >4.7k %.0f%%'
          % (100 * N[:, :3].sum(1).mean(), 100 * N[:, 3:5].sum(1).mean(), 100 * N[:, 5:].sum(1).mean()))

    dp = np.array([decay_db(S, k) for k in pos_k]).mean(0)
    dn = np.array([decay_db(S, k) for k in neg_k]).mean(0)
    print('\n[5] 峰值后衰减 dB：' + '  '.join('+%dms %+.1f' % (m, v)
                                              for m, v in zip((4, 8, 16, 32, 64, 128, 256), dp)))
    print('   非击球：      ' + '  '.join('+%dms %+.1f' % (m, v)
                                          for m, v in zip((4, 8, 16, 32, 64, 128, 256), dn)))

    # 起音前沿：峰值前 16/8/4ms 相对峰值
    def front(S, k):
        e = float(S.env[k]) + 1e-12
        return [10 * np.log10(float(S.env[max(0, k - int(m / 1000 * FPS))]) / e + 1e-12) for m in (32, 16, 8)]
    Fp = np.array([front(S, k) for k in pos_k]).mean(0)
    Fn = np.array([front(S, k) for k in neg_k]).mean(0)
    print('    前沿 -32/-16/-8ms：击球 %s   非击球 %s'
          % ('/'.join('%+.1f' % v for v in Fp), '/'.join('%+.1f' % v for v in Fn)))

    # 峰值频率（平均谱上的局部极大）
    T = np.mean([S.spec[max(0, k - 1):k + 2].mean(0) for k in pos_k], axis=0) ** 2
    f = S.f
    pk = [i for i in range(2, len(T) - 2) if T[i] == T[i - 2:i + 3].max() and 200 < f[i] < 7500]
    pk = sorted(pk, key=lambda i: -T[i])[:5]
    print('\n[6] 平均击球谱的峰值：' + '  '.join('%.0fHz' % f[i] for i in pk))

    lv_p = np.array([f_['lvl'] for f_ in fp])
    print('[7] 击球电平：p5 %.1f  p25 %.1f  中位 %.1f  p75 %.1f  p95 %.1f dB'
          % tuple(np.percentile(lv_p, [5, 25, 50, 75, 95])))
    print('    非击球电平：p5 %.1f  中位 %.1f  p95 %.1f dB'
          % tuple(np.percentile([f_['lvl'] for f_ in fn], [5, 50, 95])))

    # ---- 模型 ----
    X = np.array([[f_[k] for k in KEYS] for f_ in fp + fn], float)
    y = np.r_[np.ones(len(fp)), np.zeros(len(fn))]
    log_keys = ['low', 'mid', 'hi', 'vhi', 'r_hi', 'r_vhi', 'r_low', 'lvl']
    Z = np.zeros_like(X)
    for j, k in enumerate(KEYS):
        v = np.log(np.maximum(X[:, j], 1e-3)) if k in log_keys else X[:, j]
        Z[:, j] = (v - v.mean()) / (v.std() + 1e-9)
    a, p = loo_auc(Z, y)
    print('\n[8] 16 维模型 留一 AUC %.3f ；阈值 0.5 正保留 %.0f%% 负误通过 %.0f%%'
          % (a, 100 * (p[y > .5] >= .5).mean(), 100 * (p[y < .5] >= .5).mean()))

    # 简单 3 特征规则搜索（好落地）
    print('\n[9] 三特征规则搜索（要求正保留>=80%%，在此前提下最小负通过率）')
    best = []
    cand = [(f_['lvl'], f_['d40'], f_['width'], f_['centroid']) for f_ in fp + fn]
    L = np.array([c[0] for c in cand]); D4 = np.array([c[1] for c in cand])
    Wd = np.array([c[2] for c in cand]); C = np.array([c[3] for c in cand])
    yy = y > .5
    for th_l in (-30, -26, -22, -18, -14, -10, -6, -2):
        for th_d in (0.2, 0.3, 0.4, 0.5, 0.6):
            for th_w in (10, 12, 16, 20):
                ok = (L >= th_l) & (D4 <= th_d) & (Wd <= th_w)
                tp = ok[yy].mean(); fpr = ok[~yy].mean()
                if tp >= .8:
                    best.append((fpr, tp, th_l, th_d, th_w))
    for fpr, tp, a1, a2, a3 in sorted(best)[:6]:
        print('    lvl>=%d 且 d40<=%.1f 且 width<=%dms → 正 %d%%  负 %d%%'
              % (a1, a2, a3, 100 * tp, 100 * fpr))

    # ---- 检测器对齐检查 ----
    print('\n[10] 现有检测器 vs 你的标记')
    off = []
    for t in [h for h in auto_hits if marks[0] <= h <= marks[-1]]:
        d = mk - t
        j = np.argmin(np.abs(d))
        if abs(d[j]) < 1.0:
            off.append(d[j])
    off = np.array(off)
    print('    区间内自动击球 %d 个；与最近标记的偏差：中位 %+.3f p10 %+.3f p90 %+.3f'
          % (len([h for h in auto_hits if marks[0] <= h <= marks[-1]]),
             np.median(off), np.percentile(off, 10), np.percentile(off, 90)))
    for tol in (0.15, 0.25, 0.35, 0.50):
        a_ = sum(1 for h in auto_hits if marks[0] <= h <= marks[-1] and np.abs(mk - h).min() < tol)
        b_ = np.mean([np.abs(np.array([h for h in auto_hits if marks[0] <= h <= marks[-1]]) - t).min() < tol for t in marks])
        print('    容差 %.2fs：自动点命中标记 %.0f%% ；标记被覆盖 %.0f%%' % (tol, 100 * a_ / max(1, len([h for h in auto_hits if marks[0] <= h <= marks[-1]])), 100 * b_))

    np.save(os.path.join(ROOT, 'sig', 'vp3_pos.npy'), np.array([k / FPS for k in pos_k]))
    np.save(os.path.join(ROOT, 'sig', 'vp3_neg.npy'), np.array([k / FPS for k in neg_k]))
    # 存一份特征矩阵给画图用
    np.save(os.path.join(ROOT, 'sig', 'vp3_feat.npy'),
            np.array([[f_[k] for k in KEYS] for f_ in fp + fn], np.float32))


if __name__ == '__main__':
    main()
