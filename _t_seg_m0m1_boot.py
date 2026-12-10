# -*- coding: utf-8 -*-
"""M1 比 M0 差，是巧合还是机理？+ 每个人「区分度」到底有多薄。

两件事：
  (1) 按段自助法（bootstrap over segments，1000 次）：M0 与 M1 的 EER 差是不是噪声。
      距离用严格口径预先算好（每对归 max(折a,折b)，σ 不碰这两折），
      重抽样「段」而不是「对」，因为同人成对相关（一个人的 5 段产生 10 对）。
  (2) 每人区分度：段→本单位原型的距离（同人内部离散）vs 到最近别人原型的距离。
      真正决定能不能用的不是 EER，而是「同人最大」有没有超过「异人最小」。

只读两个缓存：chroma_idlab_stats（M0 全像素）/ chroma_humanseg（M1 人形内）。
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20
MIN_IN = 15
NF = 5
RNG = np.random.default_rng(20261209)

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; NA = z['na']; NI = z['ni']; MA = z['ma']; MI = z['mi']; CN = z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D = NS * 2
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])

frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < MIN_SEG:
        continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def wmed(V, W, ok):
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v)
        v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


def build(field_v, field_n, min_px):
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        V = field_v[ks].reshape(len(ks), D).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(2, 1).astype(np.float32)
        ok = (N >= min_px).repeat(2, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


def sigma_w(FP, VAL, skip):
    s = np.zeros(D); c = np.zeros(D)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL[a['sid']] & VAL[b['sid']]
        d = FP[a['sid']] - FP[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def dist(u, v, w, mu_, mv_):
    m = mu_ & mv_ & np.isfinite(u) & np.isfinite(v)
    k = int(m.sum())
    if k < 8:
        return np.nan
    return float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (D / k)))


def eer(A, B, lo=2.0, hi=60.0):
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    if len(A) == 0 or len(B) == 0:
        return dict(e=np.nan, th=np.nan, auc=np.nan, amax=np.nan, bmin=np.nan)
    auc = float((B[:, None] > A[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(lo, hi, 700):
        e = ((A > th).mean() + (B <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    return dict(e=100 * best[0], th=best[1], auc=auc, amax=float(A.max()), bmin=float(B.min()))


FP0, V0 = build(MA, NA, 1)
FP1, V1 = build(MI, NI, MIN_IN)

DM = {}
for tag, FP, VAL in (('M0', FP0, V0), ('M1', FP1, V1)):
    cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(FP, VAL, set(kk))
        DM[(tag, a['sid'], b['sid'])] = dist(FP[a['sid']], FP[b['sid']], cache[kk],
                                             VAL[a['sid']], VAL[b['sid']])

print('段 %d（≥%d 帧）/ 同人对 %d / 异人同场对 %d' % (len(segs), MIN_SEG, len(intra), len(inter)))
print()
base = {}
for tag in ('M0', 'M1'):
    A = np.array([DM[(tag, a['sid'], b['sid'])] for (a, b) in intra])
    B = np.array([DM[(tag, a['sid'], b['sid'])] for (a, b) in inter])
    m = eer(A, B)
    base[tag] = m
    print('%-3s EER %5.2f%%  阈 %6.2f  同人 max %6.2f  异人 min %6.2f  裕度 %+6.2f  AUC %.4f'
          % (tag, m['e'], m['th'], m['amax'], m['bmin'], m['bmin'] - m['amax'], m['auc']))
print()

# ---------- 逐对翻转 ----------
th0, th1 = base['M0']['th'], base['M1']['th']
flip = []
for (a, b) in intra:
    d0, d1 = DM[('M0', a['sid'], b['sid'])], DM[('M1', a['sid'], b['sid'])]
    r0 = d0 <= th0
    r1 = d1 <= th1
    if r0 != r1:
        flip.append(('同人', d0, d1, r0, r1, a, b))
for (a, b) in inter:
    d0, d1 = DM[('M0', a['sid'], b['sid'])], DM[('M1', a['sid'], b['sid'])]
    r0 = d0 > th0
    r1 = d1 > th1
    if r0 != r1:
        flip.append(('异人', d0, d1, r0, r1, a, b))
print('翻转 %d 对（M0 对→M1 错，或反之）：' % len(flip))
for t_, d0, d1, r0, r1, a, b in sorted(flip, key=lambda x: abs(x[2] - x[1]), reverse=True):
    print('  %s  %5.2f→%5.2f  %s→%s  #%d(%s %d-%d) vs #%d(%s %d-%d)'
          % (t_, d0, d1, '✓' if r0 else '✗', '✓' if r1 else '✗',
             a['tid'], HN[a['who']], a['f0'], a['f1'], b['tid'], HN[b['who']], b['f0'], b['f1']))
print()

# ---------- 按段自助法 ----------
sids = np.array([s['sid'] for s in segs])
B = 1000
diff = np.full(B, np.nan)
e0s = np.full(B, np.nan); e1s = np.full(B, np.nan)
for it in range(B):
    pick = RNG.choice(sids, size=len(sids), replace=True)
    A0, B0, A1, B1 = [], [], [], []
    for i in range(len(pick)):
        for j in range(i + 1, len(pick)):
            x, y = int(pick[i]), int(pick[j])
            if x == y:
                continue
            sx, sy = segs[x], segs[y]
            if sx['who'] != sy['who']:
                if min(sx['f1'], sy['f1']) - max(sx['f0'], sy['f0']) + 1 < 5:
                    continue
            k = (x, y) if x < y else (y, x)
            a_, b_ = (x, y) if x < y else (y, x)
            d0 = DM.get(('M0', a_, b_))
            d1 = DM.get(('M1', a_, b_))
            if d0 is None:
                continue
            if sx['who'] == sy['who']:
                A0.append(d0); A1.append(d1)
            else:
                B0.append(d0); B1.append(d1)
    if len(A0) < 10 or len(B0) < 6:
        continue
    m0 = eer(np.array(A0), np.array(B0)); m1 = eer(np.array(A1), np.array(B1))
    e0s[it], e1s[it] = m0['e'], m1['e']
    diff[it] = m0['e'] - m1['e']     # 正 = M1 更好

ok = np.isfinite(diff)
print('按段自助 %d 次（有效 %d）：EER 差 = M0 − M1（正数 = M1 更好）' % (B, ok.sum()))
print('  中位 %+.2f pp   90%% 区间 [%+.2f, %+.2f]   M1 更好的比例 %.0f%%'
      % (np.median(diff[ok]), np.percentile(diff[ok], 5), np.percentile(diff[ok], 95),
         100 * (diff[ok] > 0).mean()))
print('  M0 EER 中位 %.2f%%（90%% 区间 %.2f~%.2f）；M1 中位 %.2f%%（%.2f~%.2f）'
      % (np.nanmedian(e0s), np.nanpercentile(e0s, 5), np.nanpercentile(e0s, 95),
         np.nanmedian(e1s), np.nanpercentile(e1s, 5), np.nanpercentile(e1s, 95)))
print()

# ---------- 每人区分度（直接用两两距离，不走原型） ----------
print('每人区分度：这一人「自己两段之间最远」 vs 「与别人最近」')
print('%-6s %2s %5s  %-8s %-8s %-8s  %-6s  %s'
      % ('人', '段', '帧', '同人最远', '同人中位', '异人最近', '比值', '判定'))
for w_ in sorted({s['who'] for s in segs}):
    v = [s for s in segs if s['who'] == w_]
    own = [DM[('M0', a['sid'], b['sid'])] for (a, b) in intra
           if a['who'] == w_ and b['who'] == w_]
    own = [x for x in own if np.isfinite(x)]
    oth = [DM[('M0', a['sid'], b['sid'])] for (a, b) in inter if a['who'] == w_ or b['who'] == w_]
    oth = [x for x in oth if np.isfinite(x)]
    if not own or not oth:
        print('%-6s %2d %5d   （段不足，无法评估）' % (HN[w_], len(v), sum(len(s['ks']) for s in v)))
        continue
    mx, md, mn = max(own), float(np.median(own)), min(oth)
    print('%-6s %2d %5d  %8.2f %8.2f %8.2f  %6.2f  %s'
          % (HN[w_], len(v), sum(len(s['ks']) for s in v), mx, md, mn, mx / max(1e-6, mn),
             '可分' if mx < mn else '重叠'))
print()
print('整体：同人最远 %.2f，异人最近 %.2f ⇒ %s'
      % (max(x for x in [DM[('M0', a['sid'], b['sid'])] for (a, b) in intra] if np.isfinite(x)),
         min(x for x in [DM[('M0', a['sid'], b['sid'])] for (a, b) in inter] if np.isfinite(x)),
         '两类重叠，阈值只能二选一'))
