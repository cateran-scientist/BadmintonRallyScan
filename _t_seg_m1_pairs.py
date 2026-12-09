# -*- coding: utf-8 -*-
"""M1（人形硬交集）到底改了什么：逐对分数 + 逐段差值 + 细段像素数

和 `_t_chroma_humanseg_eval.py` 用同一份缓存、同一套严格交叉验证（每对归 max(折a,折b)，
σ 不用这两折），只是把「点名的那几对」和「逐段贡献」打印出来，并统计
M1 相对 M0 是**整体缩小距离**还是**只缩小某些人**。

只读，不改生产。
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
        o = np.argsort(v); v = v[o]; w = w[o]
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


FP0, V0 = build(MA, NA, 1)
FP1, V1 = build(MI, NI, MIN_IN)


def sigma_w(FP, VAL, skip):
    s = np.zeros(D); c = np.zeros(D)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL[a['sid']] & VAL[b['sid']]
        d = FP[a['sid']] - FP[b['sid']]
        s[m] += d[m] ** 2; c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    s2 = np.where(np.isfinite(s2), s2, mu) + 0.1 * mu + 0.0025
    return 1.0 / s2


def dist(u, v, w, mu_, mv_, ret_vec=False):
    m = mu_ & mv_ & np.isfinite(u) & np.isfinite(v)
    k = int(m.sum())
    if k < 8:
        return (np.nan, k, None) if ret_vec else (np.nan, k)
    per = ((u[m] - v[m]) ** 2) * w[m]                 # 每维的加权平方贡献
    d = float(np.sqrt(per.sum() * (D / k)))
    return (d, k, (m, per)) if ret_vec else (d, k)


def pair_d(a, b, FP, VAL):
    kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
    w = sigma_w(FP, VAL, set(kk))
    return dist(FP[a['sid']], FP[b['sid']], w, VAL[a['sid']], VAL[b['sid']])


def find(t, f0):
    c = [s for s in segs if s['tid'] == t and s['f0'] == f0]
    if not c:
        c = [s for s in segs if s['tid'] == t and s['f0'] <= f0 <= s['f1']]
    return c[0] if c else None


TH = {0: 14.06, 1: 16.77}   # 各口径 EER 阈值（来自 eval 输出）
print('段 %d / 同人对 %d / 异人同场对 %d' % (len(segs), len(intra), len(inter)))
print()

# ---------- 1. 点名对：M0 vs M1 ----------
PICK = [('郭/梁', 1, 0, 3, 0), ('郭/梁', 1, 0, 3, 352),
        ('张华', 2, 0, 2, 86), ('张华', 2, 0, 6, 345), ('张华', 2, 0, 32, 5080),
        ('张华', 2, 86, 31, 3271), ('张华', 2, 86, 32, 4345),
        ('张华', 31, 3271, 32, 5080), ('张华', 32, 4345, 32, 5080)]
print('== 点名对（d 越小越像；<= 阈值判同一人）')
print('%-8s %-26s %-26s %8s %8s %7s' % ('类型', '段A', '段B', 'M0', 'M1', 'M1/M0'))
for tag, ta, fa, tb, fb in PICK:
    a = find(ta, fa); b = find(tb, fb)
    if a is None or b is None:
        print('  缺段', tag, ta, fa, tb, fb); continue
    d0, _ = pair_d(a, b, FP0, V0)
    d1, _ = pair_d(a, b, FP1, V1)
    lab = '同人' if a['who'] == b['who'] else '异人'
    ja = '✓' if d0 <= TH[0] else '✗'
    jb = '✓' if d1 <= TH[1] else '✗'
    print('%-8s #%-3d(%-4s %4d-%4d,%3df) → #%-3d(%-4s %4d-%4d,%3df) %7.2f%s %7.2f%s %+6.0f%%'
          % (tag, ta, HN[a['who']][:4], a['f0'], a['f1'], len(a['ks']),
             tb, HN[b['who']][:4], b['f0'], b['f1'], len(b['ks']),
             d0, ja, d1, jb, 100 * (d1 / d0 - 1) if d0 > 0 else 0))
print('阈值：M0 %.2f / M1 %.2f' % (TH[0], TH[1]))
print()

# ---------- 2. 全体：M1 是「整体缩小」还是「挑人缩小」 ----------
rat_a = []; rat_b = []
for (a, b) in intra:
    d0, _ = pair_d(a, b, FP0, V0); d1, _ = pair_d(a, b, FP1, V1)
    if np.isfinite(d0) and d0 > 0 and np.isfinite(d1):
        rat_a.append(d1 / d0)
for (a, b) in inter:
    d0, _ = pair_d(a, b, FP0, V0); d1, _ = pair_d(a, b, FP1, V1)
    if np.isfinite(d0) and d0 > 0 and np.isfinite(d1):
        rat_b.append(d1 / d0)
rat_a = np.array(rat_a); rat_b = np.array(rat_b)
print('== M1/M0 距离比（<1 表示 M1 把两者拉近）')
print('  同人对 %d：中位 %.3f  p10 %.3f  p90 %.3f' % (len(rat_a), np.median(rat_a),
                                                   np.percentile(rat_a, 10), np.percentile(rat_a, 90)))
print('  异人对 %d：中位 %.3f  p10 %.3f  p90 %.3f' % (len(rat_b), np.median(rat_b),
                                                   np.percentile(rat_b, 10), np.percentile(rat_b, 90)))
print('  ⇒ 阈值要抬 %.0f%% 才补回平均缩小量（14.06 → 16.77 = %+.0f%%）'
      % (100 * (TH[1] / TH[0] - 1), 100 * (TH[1] / TH[0] - 1)))
# 郭/梁 的比例
for tag, ta, fa, tb, fb in PICK[:2]:
    a = find(ta, fa); b = find(tb, fb)
    d0, _ = pair_d(a, b, FP0, V0); d1, _ = pair_d(a, b, FP1, V1)
    print('  ★ %s #%d vs #%d[%d]：%.2f → %.2f（%+.0f%%），阈值线只抬了 %+.0f%%'
          % (tag, ta, tb, fb, d0, d1, 100 * (d1 / d0 - 1), 100 * (TH[1] / TH[0] - 1)))
print()

# ---------- 3. 郭/梁 逐段差值：哪些维被 M1 砍掉了 ----------
a = find(1, 0); b = find(3, 0)
print('== 郭 #1[0-556] vs 梁 #3[0-311]：逐段 |Δa|、|Δb|（M0 → M1）')
rows = []
for i, nm in enumerate(NAMES):
    row = [nm]
    for FP in (FP0, FP1):
        u, v = FP[a['sid']][2 * i:2 * i + 2], FP[b['sid']][2 * i:2 * i + 2]
        row.append(np.hypot(*(u - v)) if np.isfinite(u).all() and np.isfinite(v).all() else np.nan)
    rows.append(row)
rows = [r for r in rows if np.isfinite(r[1])]
shr = [(r[0], r[1], r[2], r[2] - r[1]) for r in rows]
for nm, d0, d1, dd in sorted(shr, key=lambda x: x[3])[:6]:
    print('  缩得最多 %-8s %5.2f → %5.2f  (%+.2f)' % (nm, d0, d1, dd))
for nm, d0, d1, dd in sorted(shr, key=lambda x: -x[3])[:4]:
    print('  反而变大 %-8s %5.2f → %5.2f  (%+.2f)' % (nm, d0, d1, dd))
print('  34 段平均 %5.2f → %5.2f' % (np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows])))
print()

# ---------- 4. 细段/粗段像素数：M1 到底留下多少 ----------
FINE = [nm for nm in NAMES if nm.startswith(('farm', 'shin', 'head', 'foot'))]
COARSE = [nm for nm in NAMES if nm not in FINE]
print('== 段内像素数（M1 保留 / M0 全部）—— 按段取 46 段的中位')
m0 = {}; m1 = {}
for sx in segs:
    for i, nm in enumerate(NAMES):
        m0.setdefault(nm, []).append(NA[sx['ks'], i])
        m1.setdefault(nm, []).append(NI[sx['ks'], i])
for grp, lst in (('粗段（躯干/上臂/大腿）', COARSE), ('细段（前臂/小腿/头/脚）', FINE)):
    r0 = np.median(np.concatenate([np.concatenate(m0[n]) for n in lst]))
    r1 = np.median(np.concatenate([np.concatenate(m1[n]) for n in lst]))
    print('  %-22s 全部 %5.0f px → 人形内 %5.0f px（保留 %3.0f%%）' % (grp, r0, r1, 100 * r1 / max(1, r0)))
for nm in ('torso1', 'farmL0', 'farmR2', 'shinL1', 'head0'):
    r0 = np.median(np.concatenate(m0[nm])); r1 = np.median(np.concatenate(m1[nm]))
    print('    %-8s %5.0f → %5.0f px（%3.0f%%）' % (nm, r0, r1, 100 * r1 / max(1, r0)))
