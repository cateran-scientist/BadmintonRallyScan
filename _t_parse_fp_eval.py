# -*- coding: utf-8 -*-
"""三种口径正面对比：只要解析 / 只要白化欧氏（几何段）/ 两者都要（2026-12-10 03:0x）

用户 12-10 02:2x：
  「试试看，只要人体解析，只要白化欧氏，或者两个都要，哪个效果好」

口径与 §31.10 完全一致：严格交叉验证（σ 只用两折都不涉及的同人对）+ 段长 ≥20 帧 + 按有效维折算。
原料：
  `chroma_lab3_*.npz`  34 段 × (L,a,b)（M0）           —— 几何族
  `parse_fp_*.npz`     28 段几何细分 + 上衣/裤 4 段带   —— 几何细分族 + 解析族
"""
from itertools import combinations
from pathlib import Path

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5

z0 = np.load(P.cache(VAR, 'chroma_lab3'), allow_pickle=True)
META0, NA0, MA30, CN0 = z0['meta'], z0['na'], z0['ma3'], z0['cn']
N0 = [str(x) for x in z0['names']]
HN, _LB = P.load_idlab(VAR)

z1 = np.load(P.cache(VAR, 'parse_fp'), allow_pickle=True)
G, GN, V, VN, QC, DONE = z1['g'], z1['gn'], z1['v'], z1['vn'], z1['qc'], z1['done']
META1 = z1['meta']
GN_NAMES = [str(x) for x in z1['gnames']]
PN_NAMES = [str(x) for x in z1['pnames']]
assert np.array_equal(META0, META1), '两个缓存的 meta 不一致'

frame = META0[:, 0].astype(int); tid = META0[:, 1].astype(int); segi = META0[:, 2].astype(int)
who = META0[:, 3].astype(int); f0a = META0[:, 4].astype(int); f1a = META0[:, 5].astype(int)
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


def wmed(VV, W, ok):
    out = np.full(VV.shape[1], np.nan, np.float32)
    for j in range(VV.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = VV[s, j]; w = W[s, j]
        o = np.argsort(v); v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


def build(field_v, field_n, min_px, use_conf=True):
    nseg = field_v.shape[1]
    D = nseg * 3
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        VV = field_v[ks].reshape(len(ks), D).astype(np.float32)
        NN = field_n[ks]
        if use_conf:
            Wc = np.where(CN0[ks] > 0, CN0[ks], 0).repeat(3, 1).astype(np.float32)
        else:
            Wc = np.ones((len(ks), D), np.float32)
        ok = (NN >= min_px).repeat(3, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, VV, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


def sigma_w(FP_, VAL_, skip):
    DW = FP_.shape[1]
    s = np.zeros(DW); c = np.zeros(DW)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL_[a['sid']] & VAL_[b['sid']]
        d = FP_[a['sid']] - FP_[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def run(tag, f, v, dim_act, verbose=False):
    A = []; B = []; cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(f, v, set(kk))
        w = cache[kk]
        u, ww = f[a['sid']], f[b['sid']]
        m = v[a['sid']] & v[b['sid']] & np.isfinite(u) & np.isfinite(ww)
        k = int(m.sum())
        need = min(8, dim_act)
        d = float(np.sqrt((((u[m] - ww[m]) ** 2) * w[m]).sum() * (dim_act / k))) if k >= max(2, need) else np.nan
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    auc = float((Bf[:, None] > Af[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(2, 80, 1600):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    th = best[1]
    cover = 100.0 * float(np.isfinite(A).mean())
    print('%-22s %3d维  EER %5.2f%%  AUC %.4f  阈 %5.2f  同人max %6.2f  异人min %6.2f  余量 %5.2f  漏 %2d  误合 %2d'
          % (tag, dim_act, 100 * best[0], auc, th, Af.max(), Bf.min(), Bf.min() - Af.max(),
             int((A > th).sum()), int((B <= th).sum())))
    if verbose:
        nm = lambda sx: '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
        for i in np.where(A > th)[0]:
            print('    漏判 %s vs %s  %.2f' % (nm(intra[i][0]), nm(intra[i][1]), A[i]))
        for i in np.where(B <= th)[0]:
            print('    误合 %s vs %s  %.2f' % (nm(inter[i][0]), nm(inter[i][1]), B[i]))
    CUR[tag] = (100 * best[0], th, A, B)
    return best[0]


CUR = {}
print('段 %d / 同人对 %d / 异人同场对 %d；缓存完成样本 %d / %d'
      % (len(segs), len(intra), len(inter), int(DONE.sum()), len(DONE)))
print()

# ---------- 几何族（旧 34 段）----------
FG, VG = build(MA30, NA0, 1)
ARM = lambda nm: nm.startswith('uarm') or nm.startswith('farm')
HEAD = lambda nm: nm.startswith('head')
i34 = [3 * j + c for j in range(len(N0)) for c in (0, 1, 2)]
iNA = [3 * j + c for j in range(len(N0)) if not ARM(N0[j]) and not HEAD(N0[j]) for c in (0, 1, 2)]
print('【A. 只要白化欧氏（几何段）】')
run('G34 全 34 段', FG[:, i34], VG[:, i34], len(i34), verbose=True)
run('G34 去臂去头 20 段', FG[:, iNA], VG[:, iNA], len(iNA))

# ---------- 几何细分族（新 28 段，躯干 8 / 大腿 4 / 小腿 4 / 脚 2）----------
GR, VR = build(G, GN, 8, False)   # 新缓存没存关键点置信度权重，这里一律等权（偏保守）
run('G28 细分 28 段', GR, VR, GR.shape[1])

# ---------- 解析族（上衣 / 裤）----------
PR, VR2 = build(V, VN, 1, False)
iU = [3 * j for j in range(5)]      # U0..U3 + Uall 的 L
iP = [3 * (5 + j) for j in range(5)]
i2 = [3 * n for n in (4, 9)]        # Uall, Pall
i8 = [3 * j + c for j in range(4) for c in (0, 1, 2)] + [3 * (5 + j) + c for j in range(4) for c in (0, 1, 2)]
i10 = [3 * j + c for j in range(10) for c in (0, 1, 2)]
print()
print('【B. 只要人体解析（上衣 / 裤裙）】')
run('P2  上衣+裤(整类)', PR[:, i2], VR2[:, i2], len(i2), verbose=True)
run('P8  上衣4带+裤4带', PR[:, i8], VR2[:, i8], len(i8), verbose=True)
run('P10 8带+两整类', PR[:, i10], VR2[:, i10], len(i10))

print()
print('【C. 两者都要】')
for tag, extra, ix in (('+P2', PR, i2), ('+P8', PR, i8), ('+P10', PR, i10)):
    f = np.concatenate([GR, extra[:, ix]], 1)
    v = np.concatenate([VR, VR2[:, ix]], 1)
    run('G28 %s' % tag, f, v, f.shape[1])
f = np.concatenate([FG[:, iNA], PR[:, i2]], 1)
v = np.concatenate([VG[:, iNA], VR2[:, i2]], 1)
run('G34去臂 + P2', f, v, f.shape[1])

print()
print('【覆盖率】每段在多少比例的同人对里，两边都有有效值（低 = 经常缺维，结论不稳）')
for tag, VAL_, nms in (('G34去臂', VG, [N0[j] for j in range(len(N0)) if not ARM(N0[j]) and not HEAD(N0[j])]),
                       ('G28', VR, GN_NAMES),
                       ('P10', VR2, PN_NAMES)):
    row = []
    for j, n in enumerate(nms):
        sel = [3 * j, 3 * j + 1, 3 * j + 2]
        cnt = 0
        for (a, b) in intra:
            if VAL_[a['sid']][sel].all() and VAL_[b['sid']][sel].all():
                cnt += 1
        row.append((n, 100.0 * cnt / len(intra)))
    print('  %-8s %s' % (tag, '  '.join('%s %.0f%%' % (n, p) for n, p in row)))

keys = list(CUR.keys())
np.savez_compressed(P.out('fp_compare.npz'),
                    **{'A%d' % i: np.array(CUR[k][2]) for i, k in enumerate(keys)},
                    **{'B%d' % i: np.array(CUR[k][3]) for i, k in enumerate(keys)},
                    th=np.array([CUR[k][1] for k in keys]),
                    eer=np.array([CUR[k][0] for k in keys]),
                    tags=np.array(keys))
print()
print('已写 sig/fp_compare.npz（%d 个口径的距离数组，供画图）' % len(keys))
