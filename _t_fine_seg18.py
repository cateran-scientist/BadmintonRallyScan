# -*- coding: utf-8 -*-
"""按用户口径重做「腿三段」：把原来大腿+小腿的 10 段**按比例**分给
大腿上部 / 膝盖 / 小腿下部，而不是整块压成 1 段（2026-12-10 13:3x）

上一版（`_t_fine_simplify.py` C 方案）只有 13 段，原因是我把
  「大腿上部」= 整条大腿前半段 1 段、「小腿下部」= 整条小腿后半段 1 段，
纵向分辨率被一刀砍光 —— 这就是它变差（G 10 段 欧氏仅 +2.92）的病根。
用户指出的正确做法：大腿上部仍要沿腿分多段，小腿下部同样，膝盖左右各自分多段。

分段几何（护膝实测，`_t_knee_probe.py`）：
  腿轴 u：大腿 t∈[0,1] → u=t/2；小腿 s∈[0,1] → u=0.5+s/2；u=0.5 是膝点。
  护膝平台 张华 u≈0.33–0.69 / 郭 u≈0.36–0.66 ⇒ 膝盖段取 u∈[1/3, 2/3]：
      大腿后 1/3（细带 j=16..23，8 带）+ 小腿前 1/3（细带 j=0..7，8 带）= 16 带
  大腿上部 = 细带 j=0..15（16 带）；小腿下部 = 细带 j=8..23（16 带）
  各段内**按位置等分**（不是按带数拍脑袋），16 带分 3 段落在 5/6/5 带。

口径：
  A0  现行 8/4/4/2（28 段 84 维，生产）
  B0  8/6/4/1（30 段 90 维，上轮最佳）
  U18 用户口径 18 段 54 维：躯干4 + 大腿上4(左右合并) + 膝L3 + 膝R3 + 小腿下3(左右合并) + 脚1(双脚合并)
  U22 同上但躯干 8 段（66 维；基准里躯干是 8，怕「躯干4」是笔误，两版都跑）
  U13 复原上一版 13 段（膝各 1 段），证实「13 段变差」是段数太少而非三段划分错
  U25 18 段但左右不合并（大腿上 4×2 + 膝 3×2 + 小腿下 3×2 + 躯干4 + 脚1）
  U18k2 膝各 2 段（看膝 3 段是否必要）
  U18t6 躯干 6 段（与 4/8 三档扫）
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

O_TH_L = NF_T
O_TH_R = NF_T + NF_L
O_SH_L = NF_T + 2 * NF_L
O_SH_R = NF_T + 3 * NF_L
O_F_L = NF_T + 4 * NF_L
O_F_R = O_F_L + NF_F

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


def rng_(o, a, b):
    return list(range(o + a, o + b))


def groups_of(n_t, n_thigh, n_shin, n_foot):
    """与 `_t_fine_eval.py` 一致：整条大腿/小腿等分，不挖膝盖（A0/B0 用）"""
    parts = [('躯干', 0, NF_T), ('大腿L', O_TH_L, O_TH_L + NF_L), ('大腿R', O_TH_R, O_TH_R + NF_L),
             ('小腿L', O_SH_L, O_SH_L + NF_L), ('小腿R', O_SH_R, O_SH_R + NF_L),
             ('脚L', O_F_L, O_F_L + NF_F), ('脚R', O_F_R, O_F_R + NF_F)]
    g, names = [], []
    for part, a, b in parts:
        k = n_t if part == '躯干' else (n_thigh if part.startswith('大腿') else
                                       (n_shin if part.startswith('小腿') else n_foot))
        step = (b - a) // k
        for j in range(k):
            g.append(list(range(a + j * step, a + (j + 1) * step)))
            names.append('%s%d' % (part, j))
    return g, names


def chop(n, k):
    """把 0..n-1 按位置 (i+0.5)/n 等分成 k 段（不按带数拍脑袋，16 带分 3 段 → 5/6/5）"""
    out = [[] for _ in range(k)]
    for i in range(n):
        b = min(k - 1, int(((i + 0.5) / n) * k))
        out[b].append(i)
    return out


def leg_side(n_up, n_knee, n_dn, side):
    """单侧腿：(大腿上部段, 膝盖段, 小腿下部段)，返回绝对细带索引的列表的列表"""
    off = 0 if side == 'L' else NF_L
    up = [[O_TH_L + off + i for i in c] for c in chop(16, n_up)]
    kb = [O_TH_L + off + i for i in range(16, 24)] + [O_SH_L + off + i for i in range(8)]
    knee = [[kb[i] for i in c] for c in chop(16, n_knee)]
    dn = [[O_SH_L + off + (i + 8) for i in c] for c in chop(16, n_dn)]
    return up, knee, dn


def make_groups(n_torso=4, n_up=4, n_knee=3, n_dn=3, merge_side=True, merge_feet=True):
    g, names = [], []
    for c in chop(NF_T, n_torso):
        g.append([i for i in c]); names.append('躯干')
    upL, kneeL, dnL = leg_side(n_up, n_knee, n_dn, 'L')
    upR, kneeR, dnR = leg_side(n_up, n_knee, n_dn, 'R')
    for j in range(n_up):
        g.append(upL[j] + upR[j] if merge_side else upL[j])
        names.append('大腿上%d' % j)
        if not merge_side:
            g.append(upR[j]); names.append('大腿上%dR' % j)
    for j in range(n_knee):
        g.append(kneeL[j]); names.append('膝L%d' % j)
        g.append(kneeR[j]); names.append('膝R%d' % j)
    for j in range(n_dn):
        g.append(dnL[j] + dnR[j] if merge_side else dnL[j])
        names.append('小腿下%d' % j)
        if not merge_side:
            g.append(dnR[j]); names.append('小腿下%dR' % j)
    if merge_feet:
        g.append(rng_(O_F_L, 0, NF_F) + rng_(O_F_R, 0, NF_F)); names.append('双脚')
    else:
        g.append(rng_(O_F_L, 0, NF_F)); names.append('脚L')
        g.append(rng_(O_F_R, 0, NF_F)); names.append('脚R')
    return g, names


def build(groups):
    nseg = len(groups)
    FP = np.full((len(segs), nseg * 3), np.nan, np.float32)
    VAL = np.zeros((len(segs), nseg * 3), bool)
    for sx in segs:
        ks = sx['ks']
        for gi, ix in enumerate(groups):
            w = FN[np.ix_(ks, ix)]
            c = w.sum(1)
            s = np.nansum(F[np.ix_(ks, ix)] * w[:, :, None], axis=1)
            ok = c >= MIN_PX
            if not ok.any():
                continue
            v = np.full((len(ks), 3), np.nan, np.float32)
            v[ok] = s[ok] / c[ok, None]
            keep = np.isfinite(v[:, 0])
            FP[sx['sid'], 3 * gi:3 * gi + 3] = np.median(v[keep], 0)
            VAL[sx['sid'], 3 * gi:3 * gi + 3] = True
    return FP, VAL


def sigma_w(FP_, VAL_, skip):
    s = np.zeros(FP_.shape[1]); c = np.zeros(FP_.shape[1])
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
    lo, hi = min(Af.min(), Bf.min()), max(Af.max(), Bf.max())
    ths = np.linspace(lo, hi, 1600)
    err = np.array([(Af > t).mean() + (Bf <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(e=100 * float(err[k]), th=float(ths[k]),
                amax=float(Af.max()), bmin=float(Bf.min()), A=Af, B=Bf)


CUR = {}


def run(tag, FP_, VAL_, metric='euclid', verbose=False):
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
    print('%-26s %3d段 %3d维  EER %5.2f%%  阈 %6.2f  同人max %6.2f  异人min %6.2f  余量 %+6.2f  漏 %2d  误合 %2d'
          % (tag, len(FP_[0]) // 3, dim_act, m['e'], m['th'], m['amax'], m['bmin'], m['bmin'] - m['amax'],
             int((m['A'] > m['th']).sum()), int((m['B'] <= m['th']).sum())))
    if verbose:
        nm = lambda sx: '#%d(%s %d-%d)' % (sx['tid'], HN[sx['who']], sx['f0'], sx['f1'])
        for i in np.where(A > m['th'])[0]:
            print('      漏判 %s vs %s  %.2f' % (nm(intra[i][0]), nm(intra[i][1]), A[i]))
        for i in np.where(B <= m['th'])[0]:
            print('      误合 %s vs %s  %.2f' % (nm(inter[i][0]), nm(inter[i][1]), B[i]))
    CUR[tag] = (m['e'], m['th'], m['bmin'] - m['amax'], int((m['A'] > m['th']).sum()),
                int((m['B'] <= m['th']).sum()))
    return m


print('段 %d / 同人对 %d / 异人同场对 %d' % (len(segs), len(intra), len(inter)))
print()

CONF = [
    ('A0 现行 8/4/4/2', groups_of(8, 4, 4, 2)),
    ('B0 8/6/4/1', groups_of(8, 6, 4, 1)),
    ('U18 躯干4/4/3/3/1', make_groups(n_torso=4)),
    ('U18b 躯干8/4/1/3/1', make_groups(n_torso=8, n_knee=1)),
    ('U19 躯干8/4/1/4/1', make_groups(n_torso=8, n_knee=1, n_dn=4)),
    ('U20 躯干8/4/2/3/1', make_groups(n_torso=8, n_knee=2)),
    ('U22 躯干8/4/3/3/1', make_groups(n_torso=8)),
    ('U23 躯干8/4/3/4/1', make_groups(n_torso=8, n_dn=4)),
    ('U24 躯干8/6/3/3/1', make_groups(n_torso=8, n_up=6)),
    ('U28 8/4/3/3/1 左右不合', make_groups(n_torso=8, merge_side=False)),
]
for tag, (g, names) in CONF:
    print('【白化欧氏】 %s' % tag)
    FP_, VAL_ = build(g)
    run(tag + ' | 欧氏', FP_, VAL_, 'euclid', verbose=tag.startswith('U18 '))
    if tag.startswith('U18 '):
        print('      ↳ %s' % ' '.join(names))
print()
for tag, (g, names) in CONF:
    FP_, VAL_ = build(g)
    run(tag + ' | 夹角', FP_, VAL_, 'cos')
print()
print('【汇总】按「余量」排序（余量 = 异人最近 − 同人最远，越大越稳）')
print('%-24s %-34s %-34s' % ('口径', '白化欧氏', '白化夹角'))
for tag, _ in CONF:
    e1 = CUR[tag + ' | 欧氏']; e2 = CUR[tag + ' | 夹角']
    print('%-24s EER %5.2f%% 余量 %+6.2f 漏%d 误%d    EER %5.2f%% 余量 %+6.2f 漏%d 误%d'
          % (tag, e1[0], e1[2], e1[3], e1[4], e2[0], e2[2], e2[3], e2[4]))
