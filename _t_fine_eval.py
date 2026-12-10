# -*- coding: utf-8 -*-
"""分段粗细 × 两种距离（白化欧氏 / 白化夹角）对比（2026-12-10 12:2x）

用户：「28 段分别是什么？躯干 6 段，大腿 6 段，小腿 8 段，脚 3 段。分别用白化欧氏和白化角度试一下」

原料 `fine_seg_*.npz`：躯干 24 细带 / 大腿 24 细带每侧 / 小腿 24 细带每侧 / 脚 12 细带每侧，
任何较粗的分段 = 相邻细带按像素数加权合并（数学上等于直接在该粗段上求像素均值）。

口径与 §31.10 / §31.11 一致：
  · 段长 ≥20 帧；同人对 = 同一人不同段两两；异人同场对 = 时间重叠 ≥5 帧的两个不同人
  · 严格交叉验证：σ 只用「两折都不涉及」的同人对拟合（λ=0.1 收缩 + 0.0025 防零）
  · 距离按有效维折算到 dim_act 维
两种距离：
  · 白化欧氏  d² = Σ ((u−v)/σ)²                （§30B 定稿）
  · 白化夹角  1 − cos_w, cos_w = Σ w·u·v / (|u|_w |v|_w), w = 1/σ²   （§30B.5 的加权余弦）
"""
from itertools import combinations

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
NF = 5
MIN_PX = 8

z = np.load(P.out('fine_seg_%s.npz' % VAR), allow_pickle=True)
F, FN, DONE, META = z['f'], z['fn'], z['done'], z['meta']
NF_T, NF_L, NF_F = int(z['nf_t']), int(z['nf_l']), int(z['nf_f'])
FN = FN.astype(np.float32)
HN, _LB = P.load_idlab(VAR)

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

# ---------------- 细带分组（任何一个分段 = 一组细带）----------------
PARTS = [('躯干', 0, NF_T), ('大腿L', NF_T, NF_T + NF_L), ('大腿R', NF_T + NF_L, NF_T + 2 * NF_L),
         ('小腿L', NF_T + 2 * NF_L, NF_T + 3 * NF_L), ('小腿R', NF_T + 3 * NF_L, NF_T + 4 * NF_L),
         ('脚L', NF_T + 4 * NF_L, NF_T + 4 * NF_L + NF_F),
         ('脚R', NF_T + 4 * NF_L + NF_F, NF_T + 4 * NF_L + 2 * NF_F)]


def groups_of(n_t, n_thigh, n_shin, n_foot):
    """返回 (分组列表, 每组的名字)"""
    g, names = [], []
    for part, a, b in PARTS:
        n_fine = b - a
        if part.startswith('躯干'):
            k = n_t
        elif part.startswith('大腿'):
            k = n_thigh
        elif part.startswith('小腿'):
            k = n_shin
        else:
            k = n_foot
        assert n_fine % k == 0, '%s 的 %d 个细带不能等分成 %d 段' % (part, n_fine, k)
        step = n_fine // k
        for j in range(k):
            g.append(list(range(a + j * step, a + (j + 1) * step)))
            names.append('%s%d' % (part, j))
    return g, names


def build(groups):
    """逐帧 → 粗段均值；再跨帧取（等权）中位。返回 (FP, VAL)"""
    nseg = len(groups)
    FP = np.full((len(segs), nseg * 3), np.nan, np.float32)
    VAL = np.zeros((len(segs), nseg * 3), bool)
    for sx in segs:
        ks = sx['ks']
        VV = np.full((len(ks), nseg, 3), np.nan, np.float32)
        CC = np.zeros((len(ks), nseg), np.float32)
        for gi, ix in enumerate(groups):
            w = FN[np.ix_(ks, ix)]                       # (帧, 细带) 像素数
            c = w.sum(1)
            s = np.nansum(F[np.ix_(ks, ix)] * w[:, :, None], axis=1)
            ok = c >= MIN_PX
            VV[ok, gi] = s[ok] / c[ok, None]
            CC[ok, gi] = c[ok]
        for gi in range(nseg):
            v = VV[:, gi, :]
            ok = np.isfinite(v[:, 0])
            out = np.full(3, np.nan, np.float32)
            if ok.any():
                out = np.median(v[ok], 0)                # 等权中位（与 §31.11 的 G28 同条件）
            FP[sx['sid'], 3 * gi:3 * gi + 3] = out
            VAL[sx['sid'], 3 * gi:3 * gi + 3] = np.isfinite(out)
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


def eer_of(A, B):
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    auc = float((Bf[:, None] > Af[None, :]).mean() + 0.5 * (Bf[:, None] == Af[None, :]).mean())
    lo, hi = min(Af.min(), Bf.min()), max(Af.max(), Bf.max())
    ths = np.linspace(lo, hi, 1600)
    err = np.array([(Af > t).mean() + (Bf <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(e=100 * float(err[k]), th=float(ths[k]), auc=auc,
                amax=float(Af.max()), bmin=float(Bf.min()), A=Af, B=Bf,
                nA=int(len(Af)), nB=int(len(Bf)))


def run(tag, FP_, VAL_, metric='euclid', verbose=False, key=None):
    dim_act = FP_.shape[1]
    A, B = [], []
    cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(FP_, VAL_, set(kk))
        w = cache[kk]
        u, v = FP_[a['sid']], FP_[b['sid']]
        m = VAL_[a['sid']] & VAL_[b['sid']] & np.isfinite(u) & np.isfinite(v)
        k = int(m.sum())
        need = max(2, min(8, dim_act))
        if k < need:
            val = np.nan
        elif metric == 'euclid':
            val = float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim_act / k)))
        else:
            ww = w[m]; uu = u[m]; vv = v[m]
            su = float((uu * uu * ww).sum()); sv = float((vv * vv * ww).sum())
            if su < 1e-12 or sv < 1e-12:
                val = np.nan
            else:
                c = float((uu * vv * ww).sum()) / np.sqrt(su * sv)
                val = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        (A if a['who'] == b['who'] else B).append(val)
    A = np.array(A); B = np.array(B)
    m = eer_of(A, B)
    print('%-30s %4d维  EER %5.2f%%  AUC %.4f  阈 %6.2f  同人max %6.2f  异人min %6.2f  余量 %+6.2f  漏 %2d  误合 %2d'
          % (tag, dim_act, m['e'], m['auc'], m['th'], m['amax'], m['bmin'], m['bmin'] - m['amax'],
             int((m['A'] > m['th']).sum()), int((m['B'] <= m['th']).sum())))
    if verbose:
        nm = lambda sx: '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
        for i in np.where(A > m['th'])[0]:
            print('    漏判 %s vs %s  %.2f' % (nm(intra[i][0]), nm(intra[i][1]), A[i]))
        for i in np.where(B <= m['th'])[0]:
            print('    误合 %s vs %s  %.2f' % (nm(inter[i][0]), nm(inter[i][1]), B[i]))
    CUR[key or tag] = (m['e'], m['th'], A, B, tag, metric, m['bmin'] - m['amax'])
    return m


CUR = {}
print('段 %d / 同人对 %d / 异人同场对 %d；缓存完成 %d / %d'
      % (len(segs), len(intra), len(inter), int(DONE.sum()), len(DONE)))
print()

SPLITS = [
    ('G28 现行  8/4/4/2', 8, 4, 4, 2),
    ('G24  6/4/4/2', 6, 4, 4, 2),
    ('G40  你的  6/6/8/3', 6, 6, 8, 3),
    ('G42  8/6/8/3', 8, 6, 8, 3),
    ('G60  12/12/12/6', 12, 12, 12, 6),
]

print('【白化欧氏】  d² = Σ((u−v)/σ)²')
store = {}
for tag, nt, nth, nsh, nf in SPLITS:
    g, names = groups_of(nt, nth, nsh, nf)
    FP_, VAL_ = build(g)
    store[tag] = (FP_, VAL_, g, names)
    m = run(tag, FP_, VAL_, 'euclid', verbose=tag.startswith('G40'), key=tag + ' | 欧氏')
    cov = 100.0 * float(np.isfinite(FP_[:, 0::3]).all(0).mean())
    print('      ↳ 段名 %s' % ' '.join(names))

print()
print('【白化夹角】  1−cos_w，w = 1/σ²（同段名、同 σ）')
for tag, nt, nth, nsh, nf in SPLITS:
    FP_, VAL_, g, names = store[tag]
    run(tag, FP_, VAL_, 'cos', key=tag + ' | 夹角')

print()
print('【汇总】按分段分组，欧氏 vs 夹角（余量 = 异人最近 − 同人最远，越大越稳）')
print('%-22s %-32s %-32s' % ('分段', '白化欧氏', '白化夹角'))
for tag, nt, nth, nsh, nf in SPLITS:
    e1 = CUR[tag + ' | 欧氏']; e2 = CUR[tag + ' | 夹角']
    print('%-22s EER %5.2f%%  余量 %+6.2f  阈 %6.2f   EER %5.2f%%  余量 %+6.2f  阈 %6.2f'
          % (tag, e1[0], e1[6], e1[1], e2[0], e2[6], e2[1]))

keys = list(CUR.keys())
np.savez_compressed(P.out('fine_compare.npz'),
                    **{'A%d' % i: np.array(CUR[k][2]) for i, k in enumerate(keys)},
                    **{'B%d' % i: np.array(CUR[k][3]) for i, k in enumerate(keys)},
                    th=np.array([CUR[k][1] for k in keys]),
                    eer=np.array([CUR[k][0] for k in keys]),
                    tags=np.array(keys))
print()
print('已写 sig/fine_compare.npz（%d 行：%d 个分段 × 2 种距离）' % (len(keys), len(SPLITS)))
