# -*- coding: utf-8 -*-
"""追问两件事（用户 12-09 10:20）：
  1) 图上 102 维白化夹角（D2）看着全面胜出，为什么长段不用？
     → 判「1.2% vs 1.4%」是不是真差距：逐对翻转清单 + 阈值敏感度 + 留一人法 + 按段自助法
  2) 最难那对 #28/#43 在 D2 下表现如何？
     → 直接打印该对在各口径下的分数、阈值、同类排名

只读：不写任何生产文件。
"""
import json
import math
from itertools import combinations

import numpy as np

src = open('P:/tracknet/_t_chroma_idlab_conc.py', encoding='utf-8').read()
exec(src.split('for MIN in (12, 20, 30):')[0])           # noqa: S102  只取 build/conc/wcosang/wdist/eer

# ---- 人名（失败就用编号） ----
try:
    _L = json.load(open('P:/tracknet/labels/identity_labels_ylp640_256.json', encoding='utf-8'))['data']
    NAMES = list(_L.get('names') or [])
except Exception:
    NAMES = []


def nm(w):
    return NAMES[w] if 0 <= w < len(NAMES) else '#%d' % w


def table(MIN):
    segs, FP = build(MIN)
    NF = 5
    fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
    r_raw = conc(FP, 'raw'); r_log = conc(FP, 'log')
    X68 = FP
    X102 = np.concatenate([FP, r_raw], 1)
    X102L = np.concatenate([FP, r_log], 1)
    intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
    inter = [(a, b) for a, b in combinations(segs, 2)
             if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]

    def fit(Xm, exf=frozenset(), exw=None):
        tr = [Xm[a['sid']] - Xm[b['sid']] for (a, b) in intra
              if int(fold[a['sid']]) not in exf and int(fold[b['sid']]) not in exf
              and not (exw is not None and (a['who'] == exw or b['who'] == exw))]
        if len(tr) < 10:
            return None
        S = np.stack(tr); s2 = (S ** 2).mean(0); lam = float(s2.mean())
        return 1.0 / (s2 + 0.1 * lam + 0.0025)

    rows = []
    for (a, b) in intra + inter:
        kk = frozenset((int(fold[a['sid']]), int(fold[b['sid']])))
        w68, w102, w102L = fit(X68, kk), fit(X102, kk), fit(X102L, kk)
        i, j = a['sid'], b['sid']
        rows.append(dict(same=(a['who'] == b['who']), who=a['who'], who2=b['who'],
                         tid=a['tid'], tid2=b['tid'], f0=a['f0'], f1=a['f1'],
                         g0=b['f0'], g1=b['f1'], La=len(a['ks']), Lb=len(b['ks']),
                         B=wcosang(X68[i], X68[j], w68),
                         C=wdist(X68[i], X68[j], w68),
                         D=wcosang(X102[i], X102[j], w102),
                         D2=wcosang(X102L[i], X102L[j], w102L),
                         E=wdist(X102[i], X102[j], w102)))
    return segs, fold, X68, X102, X102L, intra, inter, fit, rows


def split(rows, k):
    P = np.array([r[k] for r in rows if r['same']], float)
    N = np.array([r[k] for r in rows if not r['same']], float)
    return P, N


def wrong(rows, k, th):
    """按阈值 th 判错的那些对"""
    bad = []
    for r in rows:
        s = r[k]
        if not np.isfinite(s):
            continue
        if (r['same'] and s > th) or ((not r['same']) and s <= th):
            bad.append(r)
    return bad


def tag(r):
    L = min(r['La'], r['Lb'])
    if r['same']:
        return '%s #%d[%d-%d,%df] vs #%d[%d-%d,%df] min=%df' % (
            nm(r['who']), r['tid'], r['f0'], r['f1'], r['La'],
            r['tid2'], r['g0'], r['g1'], r['Lb'], L)
    return '%s #%d vs %s #%d  重叠 %d~%d' % (
        nm(r['who']), r['tid'], nm(r['who2']), r['tid2'],
        max(r['f0'], r['g0']), min(r['f1'], r['g1']))


for MIN in (12, 20):
    segs, fold, X68, X102, X102L, intra, inter, fit, rows = table(MIN)
    print('\n' + '=' * 100)
    print('MIN=%d：段 %d，同人对 %d，异人同场对 %d' % (MIN, len(segs), len(intra), len(inter)))
    print('=' * 100)
    th = {}
    for k in ('B', 'C', 'D2'):
        P, N = split(rows, k)
        auc, e, t, amax, a95, bmin = eer(P, N)
        th[k] = (t, e, amax, bmin)
        print('  %-3s AUC %.3f  EER %5.2f%%  阈 %7.2f  同人max %6.2f  异人min %6.2f  裕度 %+6.2f'
              % (k, auc, e, t, amax, bmin, bmin - amax))

    # ---------- 逐对翻转清单 ----------
    print('\n  -- 判错的到底是哪几对 --')
    for k in ('C', 'D2'):
        bad = wrong(rows, k, th[k][0])
        nS = sum(1 for r in bad if r['same']); nN = len(bad) - nS
        print('  [%s] 判错 %d 对（同人 %d / 异人 %d）' % (k, len(bad), nS, nN))
        for r in bad:
            print('      %-4s %-9s %7.2f  %s'
                  % ('漏同' if r['same'] else '误合', '', r[k], tag(r)))
    setC = set((r['tid'], r['tid2'], r['same']) for r in wrong(rows, 'C', th['C'][0]))
    setD = set((r['tid'], r['tid2'], r['same']) for r in wrong(rows, 'D2', th['D2'][0]))
    print('  只在 C 错、D2 对：%d 对；只在 D2 错、C 对：%d 对' % (len(setC - setD), len(setD - setC)))

    # ---------- 阈值敏感度 ----------
    print('\n  -- 阈值敏感度（EER 是「扫所有阈值取最好」，这里看换阈值后有多脆）--')
    print('      %-22s %-22s' % ('C 白化欧氏 68', 'D2 白化夹角 102'))
    for f in (0.8, 0.9, 1.0, 1.1, 1.2):
        cell = []
        for k in ('C', 'D2'):
            P, N = split(rows, k)
            t = th[k][0] * f
            cell.append('×%.1f 阈%6.2f 错 %5.2f%%' % (f, t, 100 * ((P > t).mean() + (N <= t).mean()) / 2))
        print('      %-24s %-24s' % (cell[0], cell[1]))

    # ---------- 留一人法 ----------
    print('\n  -- 留一人法（σ 完全不碰这个人的任何一段；只在该人有 ≥2 段时才出同人类）--')
    whos = sorted(set(s['who'] for s in segs))
    lop = {k: ([], []) for k in ('B', 'C', 'D2')}
    for p in whos:
        nseg = sum(1 for s in segs if s['who'] == p)
        w68, w102, w102L = fit(X68, frozenset(), p), fit(X102, frozenset(), p), fit(X102L, frozenset(), p)
        if w68 is None:
            print('      %-8s %d 段 → σ 拟合样本不足，跳过' % (nm(p), nseg))
            continue
        got = 0
        for r in rows:
            if p not in (r['who'], r['who2']):
                continue
            # 每对只评一次：异人对归到编号较小的那个人
            if not r['same'] and min(r['who'], r['who2']) != p:
                continue
            sid_a = None
            # 用 tid 反查 sid 不必要：直接按 tid 找 X 行
            ia = next(s['sid'] for s in segs if s['tid'] == r['tid'])
            ib = next(s['sid'] for s in segs if s['tid'] == r['tid2'])
            vals = dict(B=wcosang(X68[ia], X68[ib], w68),
                        C=wdist(X68[ia], X68[ib], w68),
                        D2=wcosang(X102L[ia], X102L[ib], w102L))
            which = 0 if r['same'] else 1
            for k in ('B', 'C', 'D2'):
                lop[k][which].append(vals[k])
            got += 1
        print('      %-8s %d 段，评了 %d 对' % (nm(p), nseg, got))
    print('      %-3s %-8s %-9s %s' % ('口径', 'AUC', 'EER', '同人最大 / 异人最小'))
    for k in ('B', 'C', 'D2'):
        if len(lop[k][0]) < 3 or len(lop[k][1]) < 3:
            print('      %-3s 同人/异人对太少，无法汇总' % k)
            continue
        auc, e, t, amax, a95, bmin = eer(lop[k][0], lop[k][1])
        print('      %-3s %.3f  %5.2f%%   %6.2f / %6.2f   （同人 %d / 异人 %d）'
              % (k, auc, e, amax, bmin, len(lop[k][0]), len(lop[k][1])))

    # ---------- 按段自助法（cluster bootstrap）----------
    print('\n  -- 按段自助法：重抽「段」，看 C 与 D2 的差距稳不稳（200 次）--')
    sid_all = np.array([s['sid'] for s in segs])
    rng = np.random.default_rng(20261209)
    dif = []
    for it in range(200):
        cnt = np.bincount(rng.choice(sid_all, size=len(sid_all), replace=True), minlength=len(segs))
        sC, wC, sD, wD = [], [], [], []
        for r in rows:
            ia = next(s['sid'] for s in segs if s['tid'] == r['tid'])
            ib = next(s['sid'] for s in segs if s['tid'] == r['tid2'])
            c = int(cnt[ia] * cnt[ib])
            if c == 0:
                continue
            sC += [r['C']] * c; wC += [0 if r['same'] else 1] * c
            sD += [r['D2']] * c; wD += [0 if r['same'] else 1] * c
        sC, wC, sD, wD = map(np.array, (sC, wC, sD, wD))
        if (wC == 0).sum() < 5 or (wC == 1).sum() < 5:
            continue
        eC = eer(sC[wC == 0], sC[wC == 1])[1]
        eD = eer(sD[wD == 0], sD[wD == 1])[1]
        dif.append(eC - eD)
    dif = np.array(dif)
    print('      C−D2 的 EER 差（正= D2 更好）：中位 %+.2f pp，5~95%% [%+.2f, %+.2f]，D2 更好的次数 %.0f%%'
          % (np.median(dif), np.percentile(dif, 5), np.percentile(dif, 95), 100 * (dif > 0).mean()))

    # ---------- 最难那几对 ----------
    print('\n  -- 点名的几对 --')
    for (t1, t2) in ((28, 43), (1, 3)):
        hit = [r for r in rows if {r['tid'], r['tid2']} == {t1, t2}]
        if not hit:
            print('      #%d/#%d 在本口径（MIN=%d）里不存在（段太短被剔）' % (t1, t2, MIN))
            continue
        r = hit[0]
        print('      #%d vs #%d  %s  %s  长 %d/%d 帧  重叠 %d~%d'
              % (t1, t2, nm(r['who']), nm(r['who2']), r['La'], r['Lb'],
                 max(r['f0'], r['g0']), min(r['f1'], r['g1'])))
        for k in ('B', 'C', 'D2'):
            P, N = split(rows, k)
            arr = P if r['same'] else N
            v = r[k]
            if r['same']:
                rank = int((arr >= v).sum())
                verdict = '判同人 ✓' if v <= th[k][0] else '判不同人 ✗'
                print('        %-3s %7.2f  阈 %6.2f  余量 %+6.2f  %s  （同类最差第 %d / %d）'
                      % (k, v, th[k][0], th[k][0] - v, verdict, rank, len(arr)))
            else:
                rank = int((arr <= v).sum())
                verdict = '判不同人 ✓' if v > th[k][0] else '判同人 ✗'
                print('        %-3s %7.2f  阈 %6.2f  余量 %+6.2f  %s  （同类最像第 %d / %d）'
                      % (k, v, th[k][0], v - th[k][0], verdict, rank, len(arr)))
