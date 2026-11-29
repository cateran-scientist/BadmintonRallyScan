# -*- coding: utf-8 -*-
"""声纹分析 v4
* 每个标记吸附到「它前面最近的一个起音峰」（人按键比声音晚 ~0.2s）
* 负样本 = 检测器自己会当成候选（rise>=1.0）但人没有标记的那些事件
  —— 这才是真正需要区分的那批「容易混」的声音
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _voicesig import (Sig, auc, load_audio, logistic_fit, loo_auc, peaks, spectrum,
                       FPS, HOP, KEYS, ROOT, SR, STATE, WIN)

PATH = r'P:\tracknet\annot.mp4'
CACHE = os.path.join(ROOT, 'sig', 'voicesig_spec.npy')
BANDS = [(900, 1900), (1900, 3200), (3200, 4700), (4700, 6800)]


def smooth(v, k=5):
    pad = np.r_[np.full(k // 2, v[0]), v, np.full(k - 1 - k // 2, v[-1])]
    c = np.cumsum(np.r_[0.0, pad])
    return ((c[k:] - c[:-k]) / k)[:len(v)]


def snap(score, t, back=0.45, fwd=0.06):
    """标记前面最近的起音峰；太弱时退回窗口内最强峰"""
    i0 = max(1, int((t - back) * FPS))
    i1 = min(len(score) - 2, int((t + fwd) * FPS))
    seg = score[i0:i1]
    idx = np.where((seg[1:-1] >= seg[:-2]) & (seg[1:-1] > seg[2:]))[0] + 1
    if not len(idx):
        return None
    k = int(idx[-1])
    if seg[k] < 0.55 * seg.max():
        k = int(idx[int(np.argmax(seg[idx]))])
    return i0 + k


def rise_series(spec):
    """按检测器的定义算 4 频段 rise 与中频绝对电平"""
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    masks = [(f >= lo) & (f < hi) for lo, hi in BANDS]
    levels = 10 * np.log10(1 + np.stack([(spec[:, m] ** 2).mean(1) for m in masks], 1))
    n = len(levels)
    rise = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - 9), max(1, i - 2)
        bg = np.median(levels[lo:hi], axis=0)
        rise[i] = sorted(levels[i] - bg)[1]
    return rise, levels[:, 1]


def candidates(rise, gap=0.10, low=1.0):
    idx = np.where((rise[1:-1] >= rise[:-2]) & (rise[1:-1] >= rise[2:]) & (rise[1:-1] >= low))[0] + 1
    out, keep = [], np.zeros(len(rise), bool)
    r = int(gap * FPS)
    for i in idx[np.argsort(-rise[idx])]:
        if keep[max(0, i - r):i + r + 1].any():
            continue
        keep[i] = True
        out.append(int(i))
    return np.array(sorted(out))


def prof(S, k, edges):
    s = S.spec[max(0, k - 1):k + 2].mean(0) ** 2
    f = S.f
    v = np.array([float(s[(f >= a) & (f < b)].sum()) for a, b in zip(edges[:-1], edges[1:])])
    return v / (v.sum() + 1e-12)


def dec(S, k, ms=(4, 8, 16, 32, 64, 128, 256)):
    e = float(S.env[k]) + 1e-12
    return [10 * np.log10(float(S.env[min(S.n - 1, k + int(m / 1000 * FPS))]) / e + 1e-12) for m in ms]


def main():
    st = json.load(open(STATE, encoding='utf-8'))
    ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
    marks = np.array(sorted(ent['hits']))
    auto_hits = np.array(sorted([h[0] if isinstance(h, list) else h for h in (ent.get('auto_hits') or [])]))

    x = load_audio(PATH)
    spec = np.load(CACHE) if os.path.exists(CACHE) else spectrum(x)
    S = Sig(spec, x)
    score = S.onset()
    rise, mid_db = rise_series(spec)

    # ---------- 吸附 ----------
    ks, offs = [], []
    for t in marks:
        k = snap(score, t)
        if k is None:
            continue
        ks.append(k)
        offs.append(t - k / FPS)
    offs = np.array(offs)
    print('[1] 标记 %d 个，吸附到 %d 个起音峰' % (len(marks), len(ks)))
    print('    标记比起音晚：中位 %+.3fs  p10 %+.3f  p90 %+.3f' %
          (np.median(offs), np.percentile(offs, 10), np.percentile(offs, 90)))
    uq = sorted(set(ks))
    print('    不同峰 %d 个（有 %d 个标记吸附到同一峰）' % (len(uq), len(ks) - len(uq)))
    pos_k = uq

    # ---------- 负样本 ----------
    cand = candidates(rise, 0.10, 0.95)
    lo, hi = marks[0] - 1, marks[-1] + 1
    neg_k = [int(k) for k in cand
             if lo <= k / FPS <= hi and np.abs(np.array(pos_k) - k).min() > 0.30 * FPS]
    print('\n[2] 检测器候选（rise>=0.95，100ms 抑制）在标注区间内 %d 个；'
          '其中离标记 >0.3s 的 %d 个当负样本'
          % (len([k for k in cand if lo <= k / FPS <= hi]), len(neg_k)))

    fp = [S.feats(k) for k in pos_k]
    fn = [S.feats(k) for k in neg_k]
    pk = np.array(pos_k)

    print('\n[3] 单特征判别力')
    print('%-9s %11s %11s %7s %s' % ('特征', '击球中位', '干扰中位', 'AUC', '击球 p10-p90'))
    rows = []
    for k in KEYS:
        a = np.array([f[k] for f in fp])
        b = np.array([f[k] for f in fn])
        au = auc(a, b)
        rows.append((abs(au - .5), k, np.median(a), np.median(b), au,
                     np.percentile(a, 10), np.percentile(a, 90)))
    for _, k, ma, mb, au, p1, p9 in sorted(rows, reverse=True):
        print('%-9s %11.3f %11.3f %7.3f  %.2f - %.2f' % (k, ma, mb, au, p1, p9))

    # 检测器自己的两个量
    st_pos = rise[pk]
    st_neg = rise[np.array(neg_k)] if neg_k else np.array([0])
    print('\n[4] 检测器的 strength（4 频段抬升第 2 小）：击球 中位 %.2f  p10 %.2f p90 %.2f'
          % (np.median(st_pos), np.percentile(st_pos, 10), np.percentile(st_pos, 90)))
    print('                              干扰 中位 %.2f  p10 %.2f p90 %.2f  → AUC %.2f'
          % (np.median(st_neg), np.percentile(st_neg, 10), np.percentile(st_neg, 90),
             auc(st_pos, st_neg)))
    print('    中频绝对电平：击球 %.1f dB，干扰 %.1f dB' % (mid_db[pk].mean(), mid_db[np.array(neg_k)].mean()))

    # ---------- 频段 ----------
    edges = [0, 300, 900, 1900, 3200, 4700, 6800, 8000]
    names = ['<300', '300-900', '0.9-1.9k', '1.9-3.2k', '3.2-4.7k', '4.7-6.8k', '6.8-8k']
    P = np.array([prof(S, k, edges) for k in pos_k])
    N = np.array([prof(S, k, edges) for k in neg_k])
    print('\n[5] 频段能量占比')
    print('%-10s %8s %8s %7s' % ('频段', '击球', '干扰', '倍数'))
    for i, nm in enumerate(names):
        print('%-10s %8.3f %8.3f %6.1fx' % (nm, P[:, i].mean(), N[:, i].mean(),
                                            P[:, i].mean() / (N[:, i].mean() + 1e-6)))

    dp = np.array([dec(S, k) for k in pos_k]).mean(0)
    dn = np.array([dec(S, k) for k in neg_k]).mean(0)
    print('\n[6] 峰值后衰减 dB')
    for i, ms in enumerate((4, 8, 16, 32, 64, 128, 256)):
        print('    +%-4dms 击球 %+.1f   干扰 %+.1f' % (ms, dp[i], dn[i]))

    # 前沿
    def edge(S, k):
        e = float(S.env[k]) + 1e-12
        return [10 * np.log10(float(S.env[max(0, k - int(m / 1000 * FPS))]) / e + 1e-12) for m in (32, 16, 8)]
    ep = np.array([edge(S, k) for k in pos_k]).mean(0)
    en = np.array([edge(S, k) for k in neg_k]).mean(0)
    print('    前沿 -32/-16/-8ms：击球 %s   干扰 %s'
          % ('/'.join('%+.1f' % v for v in ep), '/'.join('%+.1f' % v for v in en)))

    # ---------- 谱峰 ----------
    T = np.mean([S.spec[max(0, k - 1):k + 2].mean(0) for k in pos_k], 0) ** 2
    Tn = np.mean([S.spec[max(0, k - 1):k + 2].mean(0) for k in neg_k], 0) ** 2
    f = S.f
    sel = [i for i in range(2, len(T) - 2) if 200 < f[i] < 7500 and T[i] == T[i - 2:i + 3].max()]
    print('\n[7] 平均击球谱峰值（Hz）：' + '，'.join('%.0f' % f[i] for i in sorted(sel, key=lambda i: -T[i])[:6]))

    # ---------- 能量分布 ----------
    L = np.array([f_['lvl'] for f_ in fp])
    print('\n[8] 90 拍的能量分布：' + '  '.join('%d%%:%.0fdB' % (p, v)
                                               for p, v in zip((5, 25, 50, 75, 95), np.percentile(L, (5, 25, 50, 75, 95)))))
    print('    干扰事件：' + '  '.join('%d%%:%.0fdB' % (p, v)
                                      for p, v in zip((5, 50, 95), np.percentile([f_['lvl'] for f_ in fn], (5, 50, 95)))))

    # ---------- 模型 ----------
    X = np.array([[f_[k] for k in KEYS] for f_ in fp + fn], float)
    y = np.r_[np.ones(len(fp)), np.zeros(len(fn))]
    log_keys = ['low', 'mid', 'hi', 'vhi', 'r_hi', 'r_vhi', 'r_low', 'lvl']
    Z = np.zeros_like(X)
    for j, k in enumerate(KEYS):
        v = np.log(np.maximum(X[:, j], 1e-3)) if k in log_keys else X[:, j]
        Z[:, j] = (v - v.mean()) / (v.std() + 1e-9)
    a, p = loo_auc(Z, y)
    print('\n[9] 16 维模型 留一 AUC %.3f；阈值 .5 正保留 %.0f%% / 干扰误通过 %.0f%%'
          % (a, 100 * (p[y > .5] >= .5).mean(), 100 * (p[y < .5] >= .5).mean()))
    w, b = logistic_fit(Z, y, iters=900)
    print('    权重：' + '  '.join('%s %+.2f' % (KEYS[j], w[j]) for j in np.argsort(-np.abs(w))[:6]))

    # 只保留 voicing 类特征（可解释、好落地）
    sub = ['vhi', 'flat', 'hi', 'r_vhi', 'mid']
    Zs = Z[:, [KEYS.index(s) for s in sub]]
    a2, p2 = loo_auc(Zs, y)
    print('    仅用 %s 五维：AUC %.3f；阈值 .5 正 %.0f%% / 负 %.0f%%'
          % ('/'.join(sub), a2, 100 * (p2[y > .5] >= .5).mean(), 100 * (p2[y < .5] >= .5).mean()))

    # ---------- 检测器诊断 ----------
    print('\n[10] 现有检测器（auto_hits）诊断')
    ah = auto_hits[(auto_hits >= marks[0]) & (auto_hits <= marks[-1])]
    d = np.array([np.abs(pk / FPS - h).min() for h in ah])
    print('    区间内 %d 个自动点；离最近标记 <0.3s 的 %d 个（%.0f%% 是真击球）'
          % (len(ah), (d < .3).sum(), 100 * (d < .3).mean()))
    cov = np.array([np.abs(ah - t).min() for t in marks])
    for tol in (.2, .3, .5, .8):
        print('    你的 90 拍中，%.1fs 内存在自动点的：%.0f%%' % (tol, 100 * (cov < tol).mean()))

    np.save(os.path.join(ROOT, 'sig', 'vp4_pos.npy'), pk / FPS)
    np.save(os.path.join(ROOT, 'sig', 'vp4_neg.npy'), np.array(neg_k) / FPS)
    np.savez(os.path.join(ROOT, 'sig', 'vp4_feat.npz'),
             keys=np.array(KEYS), pos=X[:len(fp)], neg=X[len(fp):],
             pos_t=pk / FPS, neg_t=np.array(neg_k) / FPS,
             prof_pos=P, prof_neg=N, decay_pos=dp, decay_neg=dn,
             spec_pos=T, spec_neg=Tn, freqs=f)


if __name__ == '__main__':
    main()
