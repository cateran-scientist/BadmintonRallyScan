# -*- coding: utf-8 -*-
"""声纹分析 v5：完全复刻检测器的音频前端（WIN=384, HOP=160, 16kHz），
用它自己的 strength 口径，检查 90 个标记里它漏在哪一步。"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _voicesig import auc, load_audio, logistic_fit, loo_auc, ROOT, STATE

PATH = r'P:\tracknet\annot.mp4'
SR = 16000
WIN, HOP = 384, 160
FPSA = SR / HOP          # 100 帧/秒
BANDS = [(900, 1900), (1900, 3200), (3200, 4700), (4700, 6800)]
KEYS = ['b0', 'b1', 'b2', 'b3', 'b4', 'b5', 'r_hi', 'cent', 'flat',
        'a10', 'a20', 'a30', 'd10', 'd20', 'd30', 'd50', 'd80', 'd120', 'lvl', 'width']


def spec_of(x):
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(WIN).astype(np.float32)
    return np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)


def main():
    st = json.load(open(STATE, encoding='utf-8'))
    ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
    marks = np.array(sorted(ent['hits']))
    auto_hits = np.array(sorted([h[0] if isinstance(h, list) else h for h in (ent.get('auto_hits') or [])]))

    x = load_audio(PATH) * 32768.0          # 对齐检测器的 int16 幅度刻度
    print('音频 %.1fs' % (len(x) / SR))
    cache = os.path.join(ROOT, 'sig', 'vp5_spec.npy')
    if os.path.exists(cache):
        spec = np.load(cache)
        if spec.shape[0] != 1 + (len(x) - WIN) // HOP:
            spec = spec_of(x)
            np.save(cache, spec)
    else:
        spec = spec_of(x)
        np.save(cache, spec)
    n = spec.shape[0]
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    t = (np.arange(n) * HOP + WIN / 2) / SR

    masks = [(f >= lo) & (f < hi) for lo, hi in BANDS]
    lv = 10 * np.log10(1 + np.stack([(spec[:, m] ** 2).mean(1) for m in masks], 1))   # (n,4) dB

    # ---- 检测器的 rise / threshold / strength ----
    rise = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - 9), max(1, i - 2)
        bg = np.median(lv[lo:hi], axis=0)
        rise[i] = sorted(lv[i] - bg)[1]
    edges = np.arange(0, n, 200)
    local = np.array([np.percentile(rise[max(e - 180, 0):e + 200], 90) for e in edges])
    thr = np.maximum(7.0, 3.1 * local) if len(edges) == 1 else \
        np.maximum(7.0, 3.1 * np.interp(np.arange(n), edges, local))
    strength = rise / thr

    # ---- 候选（与 _hits 一致：strength>=1.0，210ms 内取强）----
    cand, last = [], -9.0
    for k in np.flatnonzero(strength >= 1.0):
        if t[k] - last < 0.21:
            if strength[k] > cand[-1][1]:
                cand[-1] = (t[k], strength[k], int(k))
        else:
            cand.append((t[k], strength[k], int(k)))
            last = t[k]
    ct = np.array([c[0] for c in cand])
    print('全片候选 %d 个（strength>=1.0，210ms 合并）' % len(ct))

    lo_t, hi_t = marks[0] - 1, marks[-1] + 1
    in_span = (ct >= lo_t) & (ct <= hi_t)
    print('标注区间内候选 %d 个' % in_span.sum())

    # 每个标记 → 最近的候选
    near = np.array([np.abs(ct - m).min() if len(ct) else 9 for m in marks])
    for tol in (.1, .2, .3, .5):
        print('  标记 %.1fs 内有候选的：%.0f%%' % (tol, 100 * (near < tol).mean()))

    # 候选 → 是否有标记
    near_m = np.array([np.abs(marks - c).min() for c in ct])
    for tol in (.2, .3, .5):
        print('  候选 %.1fs 内有标记的：%.0f%%（%d/%d）'
              % (tol, 100 * (near_m < tol).mean(), (near_m < tol).sum(), len(ct)))

    # ---- 特征 ----
    def feats(k):
        s = spec[max(0, k - 1):k + 2].mean(0)
        p = s ** 2
        tot = p.sum() + 1e-12
        bn = []
        for a, b in ((0, 300), (300, 900), (900, 1900), (1900, 3200), (3200, 4700), (4700, 6800)):
            m = (f >= a) & (f < b)
            bn.append(float(p[m].sum() / tot))
        cen = float((f * p).sum() / tot)
        fl = float(np.exp(np.log(s + 1e-9).mean()) / (s.mean() + 1e-9))
        r_hi = (bn[4] + bn[5]) / (bn[0] + bn[1] + bn[2] + 1e-9)
        e = float(p.sum()) + 1e-12
        a_ = [10 * np.log10(float((spec[max(0, k - d)] ** 2).sum() / e) + 1e-12) for d in (1, 2, 3)]
        d_ = []
        for ms in (10, 20, 30, 50, 80, 120):
            j = int(ms / 10)
            d_.append(10 * np.log10(float((spec[min(n - 1, k + j)] ** 2).sum() / e) + 1e-12))
        half = p.sum() * .5
        j = k
        s1 = spec[k] ** 2
        cur = s1.sum()
        while j < min(n - 1, k + 40) and cur > half:
            j += 1
            cur = (spec[j] ** 2).sum()
        width = (j - k) * 10.0
        lvl = float(10 * np.log10(1 + p.mean()))
        return dict(b0=bn[0], b1=bn[1], b2=bn[2], b3=bn[3], b4=bn[4], b5=bn[5],
                    r_hi=r_hi, cent=cen, flat=fl, a10=a_[0], a20=a_[1], a30=a_[2],
                    d10=d_[0], d20=d_[1], d30=d_[2], d50=d_[3], d80=d_[4], d120=d_[5],
                    lvl=lvl, width=width)

    # 正样本：标记最近的候选（±0.3s），没有就取 onset 峰
    pos_k, miss = [], []
    for m in marks:
        j = int(np.argmin(np.abs(ct - m))) if len(ct) else -1
        if j >= 0 and abs(ct[j] - m) < 0.30:
            pos_k.append(cand[j][2])
        else:
            k = int((m - 0.24) * FPSA)
            pos_k.append(max(1, min(n - 2, k)))
            miss.append(m)
    print('\n标记中「音频候选完全没抓到」的 %d 个（用它前面 0.24s 的帧代替）' % len(miss))

    neg = [c[2] for c in cand if lo_t <= c[0] <= hi_t and np.abs(marks - c[0]).min() >= 0.30]
    print('负样本（候选里没被标成击球的）%d 个' % len(neg))

    fp = [feats(k) for k in pos_k]
    fn = [feats(k) for k in neg]

    print('\n[特征]')
    print('%-8s %11s %11s %7s' % ('特征', '击球中位', '干扰中位', 'AUC'))
    rows = []
    for k in KEYS:
        a = np.array([d[k] for d in fp])
        b = np.array([d[k] for d in fn])
        rows.append((abs(auc(a, b) - .5), k, np.median(a), np.median(b), auc(a, b),
                     np.percentile(a, 10), np.percentile(a, 90)))
    for _, k, ma, mb, au, p1, p9 in sorted(rows, reverse=True):
        print('%-8s %11.3f %11.3f %7.3f   %.2f-%.2f' % (k, ma, mb, au, p1, p9))

    print('\n[strength] 击球 %.2f (p10 %.2f p90 %.2f)  干扰 %.2f (p10 %.2f p90 %.2f)'
          % (np.median([strength[k] for k in pos_k]), np.percentile([strength[k] for k in pos_k], 10),
             np.percentile([strength[k] for k in pos_k], 90),
             np.median([strength[k] for k in neg]) if neg else 0,
             np.percentile([strength[k] for k in neg], 10) if neg else 0,
             np.percentile([strength[k] for k in neg], 90) if neg else 0))

    X = np.array([[d[k] for k in KEYS] for d in fp + fn], float)
    y = np.r_[np.ones(len(fp)), np.zeros(len(fn))]
    log_keys = ['b0', 'b1', 'b2', 'b3', 'b4', 'b5', 'r_hi', 'lvl']
    Z = np.zeros_like(X)
    for j, k in enumerate(KEYS):
        v = np.log(np.maximum(X[:, j], 1e-3)) if k in log_keys else X[:, j]
        Z[:, j] = (v - v.mean()) / (v.std() + 1e-9)
    a, p = loo_auc(Z, y)
    print('[模型] 留一 AUC %.3f；阈值 .5 正保留 %.0f%%  负误通过 %.0f%%'
          % (a, 100 * (p[y > .5] >= .5).mean(), 100 * (p[y < .5] >= .5).mean()))
    w, b = logistic_fit(Z, y, iters=900)
    print('权重：' + '  '.join('%s %+.2f' % (KEYS[j], w[j]) for j in np.argsort(-np.abs(w))[:7]))

    # 运动门控诊断：audio 候选有、auto_hits 无 → 被运动门控/STRENGTH 杀掉
    ok = np.array([np.abs(auto_hits - p_ / FPSA).min() < 0.25 if len(auto_hits) else False
                   for p_ in pos_k])
    print('\n[运动门控] 你的 90 拍里：音频候选命中 %.0f%%，最终 auto_hits 命中 %.0f%% → '
          '约 %.0f%% 被运动门控/强度门限滤掉'
          % (100 * (near < .3).mean(), 100 * ok.mean(), 100 * ((near < .3).mean() - ok.mean())))

    np.savez(os.path.join(ROOT, 'sig', 'vp5.npz'), keys=np.array(KEYS),
             pos=X[:len(fp)], neg=X[len(fp):], marks=marks, pos_k=np.array(pos_k),
             neg_k=np.array(neg), strength_pos=np.array([strength[k] for k in pos_k]),
             strength_neg=np.array([strength[k] for k in neg]) if neg else np.array([]))


if __name__ == '__main__':
    main()
