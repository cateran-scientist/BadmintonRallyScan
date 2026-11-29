# -*- coding: utf-8 -*-
"""用用户完整标注的前 4 分钟，做无偏的声纹分析。

与 _voicesig.py 的区别：
  * 负样本只从「已完整标注的区间」里取（用户标了 7-236s 的每一拍），
    所以「没被标成击球的起音」才真的是负样本，不会被后半段未标注的
    真击球污染。
  * 先测「标记时刻 - 音频起音」的偏差，即人的反应延迟，再对齐。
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


def load_entry(path):
    st = json.load(open(STATE, encoding='utf-8'))
    for _, v in st.items():
        if isinstance(v, dict) and os.path.normcase(v.get('path', '')) == os.path.normcase(path):
            return v
    return None


def match_marks(marks, score, lo=0.55, hi=0.12):
    """每个标记找 [t-lo, t+hi] 内最强的起音；返回 (峰索引, 偏差 t_mark - t_peak)"""
    out = []
    for t in marks:
        i0 = max(0, int((t - lo) * FPS))
        i1 = min(len(score) - 1, int((t + hi) * FPS))
        if i1 <= i0:
            continue
        k = i0 + int(np.argmax(score[i0:i1]))
        out.append((k, t - k / FPS))
    return out


def band_profile(S, k, edges):
    s = S.spec[max(0, k - 1):k + 2].mean(axis=0) ** 2
    f = S.f
    v = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (f >= a) & (f < b)
        v.append(float(s[m].sum()))
    v = np.array(v)
    return v / (v.sum() + 1e-12)


def decay_db(S, k):
    e = float(S.env[k]) + 1e-12
    out = []
    for ms in (4, 8, 16, 32, 64, 128, 256):
        j = min(S.n - 1, k + int(ms / 1000 * FPS))
        out.append(10 * np.log10(float(S.env[j]) / e + 1e-12))
    return out


def main():
    ent = load_entry(PATH)
    marks = sorted(ent.get('hits') or [])
    neg_marks = sorted(ent.get('neg_hits') or [])
    auto_hits = sorted([h[0] if isinstance(h, list) else h for h in (ent.get('auto_hits') or [])])
    manual = ent.get('manual') or []
    print('标记击球 %d 个，%.2f - %.2f s' % (len(marks), marks[0], marks[-1]))

    print('解码音频…')
    x = load_audio(PATH)
    print('  %.1fs' % (len(x) / SR))
    spec = None
    if os.path.exists(CACHE):
        spec = np.load(CACHE)
        if spec.shape[0] * HOP > len(x) - WIN:
            spec = None
    if spec is None:
        spec = spectrum(x)
        np.save(CACHE, spec)
    S = Sig(spec, x)
    score = S.onset()

    # ---------- 1. 人的反应延迟 ----------
    M = match_marks(marks, score)
    deltas = np.array([d for _, d in M])
    print('\n[1] 标记相对音频起音的偏差：中位 %+.3fs  p10 %+.3f  p90 %+.3f  std %.3f'
          % (np.median(deltas), np.percentile(deltas, 10), np.percentile(deltas, 90), deltas.std()))
    # 反过来：如果按固定延迟对齐，对齐后 score 峰值的强度
    print('    说明：正数=标记晚于起音（按压/看到的延迟）')

    # ---------- 2. 正/负样本 ----------
    pos_k = sorted({k for k, _ in M})
    t_lo, t_hi = marks[0] - 1.0, marks[-1] + 1.0
    all_pk = peaks(score, 0.8, 0.10)
    neg_k, pos_set = [], set(pos_k)
    mk = np.array(marks)
    for k in all_pk:
        t = k / FPS
        if not (t_lo <= t <= t_hi):
            continue
        if int(np.abs(mk - t).min() * FPS) < int(0.36 * FPS):
            continue
        if any(abs(k - p) < int(0.10 * FPS) for p in pos_set):
            continue
        neg_k.append(k)
    # 去掉能量太低的（环境底噪，不算「声音事件」）
    lvl_all = np.array([20 * np.log10(np.sqrt(S.env[k] / (WIN / 2)) + 1e-9) for k in neg_k])
    keep = lvl_all > -45
    print('\n[2] 标注区间内：起音事件 %d 个，未标记（负样本）%d 个，其中高于 -45dB 的 %d 个'
          % (len(all_pk), len(neg_k), int(keep.sum())))
    neg_k = [k for k, ok in zip(neg_k, keep) if ok]

    fp = [S.feats(k) for k in pos_k]
    fn = [S.feats(k) for k in neg_k]
    print('    正 %d  负 %d' % (len(fp), len(fn)))

    # ---------- 3. 逐特征 AUC ----------
    print('\n[3] 单特征判别力（按 |AUC-0.5| 排序）')
    print('%-9s %11s %11s %7s' % ('特征', '正样本中位', '负样本中位', 'AUC'))
    rows = []
    for k in KEYS:
        a = np.array([f[k] for f in fp])
        b = np.array([f[k] for f in fn])
        au = auc(a, b)
        rows.append((abs(au - 0.5), k, np.median(a), np.median(b), au))
    for _, k, ma, mb, au in sorted(rows, reverse=True):
        print('%-9s %11.3f %11.3f %7.3f' % (k, ma, mb, au))

    # ---------- 4. 声纹形状（人能读懂的部分）----------
    edges = [0, 300, 900, 1900, 3200, 4700, 6800, 8000]
    names = ['<300', '300-900', '0.9-1.9k', '1.9-3.2k', '3.2-4.7k', '4.7-6.8k', '6.8-8k']
    P = np.array([band_profile(S, k, edges) for k in pos_k])
    N = np.array([band_profile(S, k, edges) for k in neg_k])
    print('\n[4] 能量按频段分布（峰值帧，各频段占 0-8kHz 的比例）')
    print('%-10s %8s %8s %8s' % ('频段', '击球', '非击球', '差值'))
    for i, nm in enumerate(names):
        print('%-10s %8.3f %8.3f %+8.3f' % (nm, P[:, i].mean(), N[:, i].mean(),
                                            P[:, i].mean() - N[:, i].mean()))
    print('  击球能量：<2kHz %.0f%% / 2-4.7kHz %.0f%% / >4.7kHz %.0f%%'
          % (100 * P[:, :3].sum(1).mean(), 100 * P[:, 3:5].sum(1).mean(),
             100 * P[:, 5:].sum(1).mean()))

    dp = np.array([decay_db(S, k) for k in pos_k])
    dn = np.array([decay_db(S, k) for k in neg_k])
    print('\n[5] 峰值后的衰减（相对峰值，dB）')
    print('%-8s %8s %8s' % ('时间', '击球', '非击球'))
    for i, ms in enumerate((4, 8, 16, 32, 64, 128, 256)):
        print('%-8s %8.1f %8.1f' % ('+%dms' % ms, dp[:, i].mean(), dn[:, i].mean()))

    # ---------- 5. 击球内部的差异 ----------
    lv = np.array([f['lvl'] for f in fp])
    ce = np.array([f['centroid'] for f in fp])
    q = np.argsort(lv)
    print('\n[6] 击球自身的分布')
    print('  电平 dB：p10 %.1f  中位 %.1f  p90 %.1f（跨 %.1f dB）'
          % (np.percentile(lv, 10), np.median(lv), np.percentile(lv, 90),
             np.percentile(lv, 90) - np.percentile(lv, 10)))
    print('  质心 Hz：p10 %.0f  中位 %.0f  p90 %.0f'
          % (np.percentile(ce, 10), np.median(ce), np.percentile(ce, 90)))
    print('  最轻的 8 拍（dB / 质心 / 衰减+32ms）：')
    for i in q[:8]:
        f = fp[i]
        print('    %7.2fs  %5.1f dB  %5.0f Hz  %+5.1f dB'
              % (pos_k[i] / FPS, f['lvl'], f['centroid'], decay_db(S, pos_k[i])[3]))
    print('  最响的 5 拍：')
    for i in q[-5:]:
        f = fp[i]
        print('    %7.2fs  %5.1f dB  %5.0f Hz' % (pos_k[i] / FPS, f['lvl'], f['centroid']))

    # ---------- 6. 模板匹配（平均对数谱）----------
    def logspec(k):
        s = spec[max(0, k - 1):k + 2].mean(axis=0)
        v = np.log(s + 1e-6)
        return v / (np.linalg.norm(v) + 1e-12)
    T = np.mean([logspec(k) for k in pos_k], axis=0)
    T /= np.linalg.norm(T) + 1e-12
    sp = np.array([float(logspec(k) @ T) for k in pos_k])
    sn = np.array([float(logspec(k) @ T) for k in neg_k])
    print('\n[7] 与「平均击球谱」的余弦相似度：正 中位 %.3f  负 中位 %.3f  AUC %.3f'
          % (np.median(sp), np.median(sn), auc(sp, sn)))

    # ---------- 7. 逻辑回归 ----------
    X = np.array([[f[k] for k in KEYS] for f in fp + fn], float)
    y = np.r_[np.ones(len(fp)), np.zeros(len(fn))]
    log_keys = ['low', 'mid', 'hi', 'vhi', 'r_hi', 'r_vhi', 'r_low', 'lvl']
    Z = np.zeros_like(X)
    for j, k in enumerate(KEYS):
        v = np.log(np.maximum(X[:, j], 1e-3)) if k in log_keys else X[:, j]
        Z[:, j] = (v - v.mean()) / (v.std() + 1e-9)
    a, p = loo_auc(Z, y)
    print('\n[8] 16 维声纹模型 留一 AUC = %.3f   (阈值 0.5: 正保留 %.0f%%, 负误通过 %.0f%%)'
          % (a, 100 * (p[y > .5] >= .5).mean(), 100 * (p[y < .5] >= .5).mean()))
    w, b = logistic_fit(Z, y, iters=900)
    for j in np.argsort(-np.abs(w))[:8]:
        print('    %-9s %+6.2f' % (KEYS[j], w[j]))

    # ---------- 8. 当前检测器 vs 标记 ----------
    in_span = [t for t in auto_hits if t_lo <= t <= t_hi]
    hit_ok = sum(1 for t in in_span if np.abs(mk - t).min() < 0.25)
    rec = hit_ok / max(1, len(in_span))
    cov = np.mean([np.abs(np.array(in_span) - t).min() < 0.25 for t in marks]) if in_span else 0
    print('\n[9] 当前检测器在标注区间内：%d 个击球点，其中 %d 个与你标的重合（%.0f%%）；'
          '你的 %d 拍里有 %.0f%% 被它抓到'
          % (len(in_span), hit_ok, 100 * rec, len(marks), 100 * cov))

    # 落选/多出的样本留给后续看
    np.save(os.path.join(ROOT, 'sig', 'vp2_pos.npy'), np.array([k / FPS for k in pos_k]))
    np.save(os.path.join(ROOT, 'sig', 'vp2_neg.npy'), np.array([k / FPS for k in neg_k]))
    print('\n已保存 sig/vp2_pos.npy（%d）/ vp2_neg.npy（%d）' % (len(pos_k), len(neg_k)))
    if neg_marks:
        print('（人工干扰标记 %d 个暂未参与，样本太少时可单独看）' % len(neg_marks))


if __name__ == '__main__':
    main()
