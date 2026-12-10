# -*- coding: utf-8 -*-
"""留一人验证（2026-12-10 14:2x）

目的：d′ 极大点是在同一批 6 人 47 段上爬出来的，天然带乐观偏差。
问：把一个人彻底排除在 σ 拟合之外，只看「涉及这个人的配对」，d′ 优势还剩多少？

每折 h：
  σ_h  ← 只用「两端都不是 h」的同人对拟合
  测试对 ← 至少一端是 h 的同人对 / 异人同场对
  报：d′（欧氏、夹角）、EER、1-NN 识别率（h 的每个段找最近邻，是否同人）

汇总：6 折的 d′ 均值 / 最小值；并做配对比较（A 对 B 逐折谁高），比看均值更可靠。
"""
from itertools import combinations

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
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
NSEG = len(segs)
WHO = np.array([s['who'] for s in segs])
PEOPLE = sorted(set(WHO.tolist()))
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def chop(n, k):
    out = [[] for _ in range(k)]
    for i in range(n):
        b = min(k - 1, int(((i + 0.5) / n) * k))
        out[b].append(i)
    return out


def leg_side(n_up, n_knee, n_dn, side):
    off = 0 if side == 'L' else NF_L
    up = [[O_TH_L + off + i for i in c] for c in chop(16, n_up)]
    kb = [O_TH_L + off + i for i in range(16, 24)] + [O_SH_L + off + i for i in range(8)]
    knee = [[kb[i] for i in c] for c in chop(16, n_knee)]
    dn = [[O_SH_L + off + (i + 8) for i in c] for c in chop(16, n_dn)]
    return up, knee, dn


def make_groups(n_torso, n_up, n_knee, n_dn):
    g = []
    for c in chop(NF_T, n_torso):
        g.append(list(c))
    upL, kneeL, dnL = leg_side(n_up, n_knee, n_dn, 'L')
    upR, kneeR, dnR = leg_side(n_up, n_knee, n_dn, 'R')
    for j in range(n_up):
        g.append(upL[j] + upR[j])
    for j in range(n_knee):
        g.append(kneeL[j]); g.append(kneeR[j])
    for j in range(n_dn):
        g.append(dnL[j] + dnR[j])
    g.append(list(range(O_F_L, O_F_L + NF_F)) + list(range(O_F_R, O_F_R + NF_F)))
    return g


def groups_old(n_t, n_th, n_sh, n_f):
    PARTS = [('t', 0, NF_T), ('thL', NF_T, NF_T + NF_L), ('thR', NF_T + NF_L, NF_T + 2 * NF_L),
             ('shL', NF_T + 2 * NF_L, NF_T + 3 * NF_L), ('shR', NF_T + 3 * NF_L, NF_T + 4 * NF_L),
             ('fL', NF_T + 4 * NF_L, NF_T + 4 * NF_L + NF_F),
             ('fR', NF_T + 4 * NF_L + NF_F, NF_T + 4 * NF_L + 2 * NF_F)]
    g = []
    for tag, a, b in PARTS:
        k = {'t': n_t, 'thL': n_th, 'thR': n_th, 'shL': n_sh, 'shR': n_sh, 'fL': n_f, 'fR': n_f}[tag]
        step = (b - a) // k
        for j in range(k):
            g.append(list(range(a + j * step, a + (j + 1) * step)))
    return g


def build(groups):
    nseg = len(groups)
    FP = np.full((NSEG, nseg * 3), np.nan, np.float32)
    VAL = np.zeros((NSEG, nseg * 3), bool)
    for sx in segs:
        ks = sx['ks']
        VV = np.full((len(ks), nseg, 3), np.nan, np.float32)
        for gi, ix in enumerate(groups):
            w = FN[np.ix_(ks, ix)]
            c = w.sum(1)
            s = np.nansum(F[np.ix_(ks, ix)] * w[:, :, None], axis=1)
            ok = c >= MIN_PX
            VV[ok, gi] = s[ok] / c[ok, None]
        for gi in range(nseg):
            v = VV[:, gi, :]
            ok = np.isfinite(v[:, 0])
            if ok.any():
                FP[sx['sid'], 3 * gi:3 * gi + 3] = np.median(v[ok], 0)
                VAL[sx['sid'], 3 * gi:3 * gi + 3] = True
    return FP, VAL


def sigma_from(FP_, VAL_, pairs):
    s = np.zeros(FP_.shape[1]); c = np.zeros(FP_.shape[1])
    for (a, b) in pairs:
        m = VAL_[a['sid']] & VAL_[b['sid']]
        d = FP_[a['sid']] - FP_[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2))
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def one_dist(FP_, VAL_, w, u, v, metric, dim):
    m = VAL_[u] & VAL_[v] & np.isfinite(FP_[u]) & np.isfinite(FP_[v])
    k = int(m.sum())
    if k < max(2, min(8, dim)):
        return np.nan
    a = FP_[u][m]; b = FP_[v][m]; ww = w[m]
    if metric == 'E':
        return float(np.sqrt((((a - b) ** 2) * ww).sum() * (dim / k)))
    sa = (a * a * ww).sum(); sb = (b * b * ww).sum()
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.degrees(np.arccos(np.clip((a * b * ww).sum() / np.sqrt(sa * sb), -1, 1))))


def pair_dists(FP_, VAL_, w, pairs, metric):
    dim = FP_.shape[1]
    return np.array([one_dist(FP_, VAL_, w, a['sid'], b['sid'], metric, dim) for a, b in pairs])


def dp_of(A, B):
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    if len(Af) < 3 or len(Bf) < 3:
        return np.nan
    return float((Bf.mean() - Af.mean()) / np.sqrt(0.5 * (Af.std(ddof=1) ** 2 + Bf.std(ddof=1) ** 2)))


def eer_of(A, B):
    """EER：漏判率 = 误合率 的平衡点。阈值 t：同人 > t 记漏判，异人 < t 记误合。"""
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    if len(Af) < 3 or len(Bf) < 3:
        return np.nan
    ts = np.unique(np.concatenate([Af, Bf]))
    best, bt = 1e9, np.nan
    for t in ts:
        miss = (Af > t).mean(); wrong = (Bf < t).mean()
        if abs(miss - wrong) < best:
            best, bt = abs(miss - wrong), 0.5 * (miss + wrong)
    return float(bt)


def nn_acc(FP_, VAL_, w, metric, targets):
    """对 targets 里的每个段，在全部其他段里找最近邻，看是不是同人。"""
    dim = FP_.shape[1]
    hit = 0; tot = 0; miss = []
    for s in targets:
        best, bw = np.inf, -1
        for o in segs:
            if o['sid'] == s['sid']:
                continue
            d = one_dist(FP_, VAL_, w, s['sid'], o['sid'], metric, dim)
            if np.isfinite(d) and d < best:
                best, bw = d, o['who']
        if bw >= 0:
            tot += 1
            if bw == s['who']:
                hit += 1
            else:
                miss.append((s['sid'], s['who'], bw, s['f0'], s['f1']))
    return hit, tot, miss


CONF = [
    ('现行 8/4/4/2', lambda: groups_old(8, 4, 4, 2)),
    ('8/6/4/1', lambda: groups_old(8, 6, 4, 1)),
    ('起点 8/4/3/3', lambda: make_groups(8, 4, 3, 3)),
    ('欧氏d′峰 6/4/4/3', lambda: make_groups(6, 4, 4, 3)),
    ('夹角d′峰 9/4/2/2', lambda: make_groups(9, 4, 2, 2)),
    ('联合峰 9/6/4/2', lambda: make_groups(9, 6, 4, 2)),
]

print('留一人验证：%d 段 / %d 人 / 同人 %d 对 / 异人同场 %d 对'
      % (NSEG, len(PEOPLE), len(intra), len(inter)))
print('各人段数：' + '  '.join('人%d=%d' % (h, int((WHO == h).sum())) for h in PEOPLE))
print('每折：σ 只用「两端都不是被留出者」的同人对拟合；测试对 = 至少一端是被留出者。')
print()

DATA = {}
for tag, fn in CONF:
    g = fn()
    FP_, VAL_ = build(g)
    dim = FP_.shape[1]
    row = dict(dim=dim, nseg=len(g), folds={})
    for h in PEOPLE:
        fit_pairs = [(a, b) for a, b in intra if a['who'] != h and b['who'] != h]
        te_intra = [(a, b) for a, b in intra if a['who'] == h or b['who'] == h]
        te_inter = [(a, b) for a, b in inter if a['who'] == h or b['who'] == h]
        w = sigma_from(FP_, VAL_, fit_pairs)
        rec = {}
        for metric in ('E', 'C'):
            A = pair_dists(FP_, VAL_, w, te_intra, metric)
            B = pair_dists(FP_, VAL_, w, te_inter, metric)
            hit, tot, miss = nn_acc(FP_, VAL_, w, metric, [s for s in segs if s['who'] == h])
            mg = np.nan
            if np.isfinite(A).any() and np.isfinite(B).any():
                mg = float(np.nanmin(B) - np.nanmax(A))
            rec[metric] = dict(dp=dp_of(A, B), eer=eer_of(A, B), hit=hit, tot=tot, miss=miss,
                               margin=mg,
                               nA=int(np.isfinite(A).sum()), nB=int(np.isfinite(B).sum()))
        row['folds'][h] = rec
    DATA[tag] = row

hdr = '%-18s %-5s %-6s %-9s %-9s %-9s %-11s %-11s %-9s'
print('【留一人：6 折汇总】')
print(hdr % ('配置', '距离', '段/维', 'd′均值', 'd′最小', 'EER均值', '1-NN 识别率', '余量均值', '余量最小'))
print('-' * 112)
for tag, _ in CONF:
    r = DATA[tag]
    for metric, cn in (('E', '欧氏'), ('C', '夹角')):
        dps = np.array([r['folds'][h][metric]['dp'] for h in PEOPLE])
        eers = np.array([r['folds'][h][metric]['eer'] for h in PEOPLE])
        mgs = np.array([r['folds'][h][metric]['margin'] for h in PEOPLE])
        hit = sum(r['folds'][h][metric]['hit'] for h in PEOPLE)
        tot = sum(r['folds'][h][metric]['tot'] for h in PEOPLE)
        print(hdr % (tag, cn, '%d/%d' % (r['nseg'], r['dim']),
                     '%.2f' % np.nanmean(dps), '%.2f' % np.nanmin(dps),
                     '%.2f%%' % (100 * np.nanmean(eers)),
                     '%d/%d %.0f%%' % (hit, tot, 100.0 * hit / max(1, tot)),
                     '%+.2f' % np.nanmean(mgs), '%+.2f' % np.nanmin(mgs)))
    print()

print('=' * 112)
print('【逐折 d′（欧氏）】')
print('%-18s' % '配置' + ''.join('%10s' % ('人%d' % h) for h in PEOPLE) + '%10s' % '均值')
for tag, _ in CONF:
    r = DATA[tag]
    vals = [r['folds'][h]['E']['dp'] for h in PEOPLE]
    print('%-18s' % tag + ''.join('%10.2f' % v for v in vals) + '%10.2f' % np.nanmean(vals))
print()
print('【逐折 d′（夹角）】')
print('%-18s' % '配置' + ''.join('%10s' % ('人%d' % h) for h in PEOPLE) + '%10s' % '均值')
for tag, _ in CONF:
    r = DATA[tag]
    vals = [r['folds'][h]['C']['dp'] for h in PEOPLE]
    print('%-18s' % tag + ''.join('%10.2f' % v for v in vals) + '%10.2f' % np.nanmean(vals))
print()

print('=' * 112)
print('【配对比较】逐折比大小（赢/平/输），比看均值可靠')
PAIRS = [('欧氏d′峰 6/4/4/3', '现行 8/4/4/2'), ('欧氏d′峰 6/4/4/3', '8/6/4/1'),
         ('欧氏d′峰 6/4/4/3', '起点 8/4/3/3'), ('欧氏d′峰 6/4/4/3', '联合峰 9/6/4/2'),
         ('夹角d′峰 9/4/2/2', '欧氏d′峰 6/4/4/3')]
for metric, cn in (('E', '欧氏'), ('C', '夹角')):
    print('-- 用 %s d′ 比较' % cn)
    for A, B in PAIRS:
        w_ = l_ = t_ = 0
        for h in PEOPLE:
            va = DATA[A]['folds'][h][metric]['dp']
            vb = DATA[B]['folds'][h][metric]['dp']
            if abs(va - vb) < 1e-9:
                t_ += 1
            elif va > vb:
                w_ += 1
            else:
                l_ += 1
        print('   %-18s vs %-18s  赢%2d 平%2d 输%2d' % (A, B, w_, t_, l_))
    print()

print('=' * 112)
print('【各人段数】')
for h in PEOPLE:
    print('  人%d：%d 段' % (h, int((WHO == h).sum())))

print('=' * 112)
print('【1-NN 认错的段】（段号 / 本人 / 被认成 / 起止帧）')
for tag, _ in CONF:
    for metric, cn in (('E', '欧氏'), ('C', '夹角')):
        ms = []
        for h in PEOPLE:
            ms += DATA[tag]['folds'][h][metric]['miss']
        if ms:
            print('  %-18s %s  %s' % (tag, cn, '  '.join('#%d(人%d→人%d,%d-%d)' % m for m in ms)))
        else:
            print('  %-18s %s  无' % (tag, cn))
