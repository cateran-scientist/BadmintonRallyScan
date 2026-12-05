# -*- coding: utf-8 -*-
"""干净段声纹 v6：训练 + 阈值扫描 + 帕累托前沿。

验收口径：检测率 38/38 (>99%)，误报 0 (<1%)。
"""
import json

import numpy as np

F = np.load('sig/c5_feats.npy')
T = np.load('sig/c5_ev_t.npy')
pos = np.load('sig/c5_pos.npy')
pos_serve = np.load('sig/c5_pos_serve.npy')

st = json.load(open('app_state.json', encoding='utf-8'))
ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
H = np.array(sorted(float(h) for h in ent['hits']))
R = [(float(a), float(b)) for a, b in ent['manual']]
firsts = set()
for a, b in R:
    c = [h for h in H if a - 0.3 <= h <= b + 0.3]
    if c:
        firsts.add(round(min(c), 3))
eval_set = np.array([h for h in H if h <= 170.0 and round(h, 3) not in firsts])
serve_set = np.array([h for h in H if h <= 170.0 and round(h, 3) in firsts])

NAMES = ['snr', 'rise', 'fall', 'dur', 'punch', 'pre_q', 'ring', 'centroid', 'slope', 'lohi', 'hfr',
         'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bstd'] + ['b%d' % i for i in range(24)]
y = (pos | pos_serve).astype(int)


def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return 0.5
    allv = np.concatenate([p, n])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    rp = ranks[:len(p)].sum()
    return (rp - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def fit_logreg(Xtr, ytr, lam=1.0, iters=60):
    n, d = Xtr.shape
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Xb = np.hstack([np.ones((n, 1)), (Xtr - mu) / sd])
    w = np.zeros(d + 1)
    for _ in range(iters):
        z = np.clip(Xb @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        W = np.maximum(p * (1 - p), 1e-6)
        A = Xb.T @ (Xb * W[:, None])
        g = Xb.T @ (ytr - p)
        A[np.arange(1, d + 1), np.arange(1, d + 1)] += lam
        g[1:] -= lam * w[1:]
        try:
            step = np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            break
        w += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return w, mu, sd


def predict(Xte, w, mu, sd):
    Z = (Xte - mu) / sd
    return 1 / (1 + np.exp(-np.clip(np.hstack([np.ones((len(Xte), 1)), Z]) @ w, -30, 30)))


print('样本 %d（正 %d / 负 %d）' % (len(y), y.sum(), (1 - y).sum()))
print('\n== 单特征 AUC ==')
au = []
for i, nm in enumerate(NAMES):
    a = auc(F[y == 1, i], F[y == 0, i])
    au.append((abs(a - 0.5), nm, a))
for _, nm, a in sorted(au, reverse=True)[:10]:
    print('  %-10s AUC %.3f' % (nm, a))

# ---- 简单规则：5-8kHz 抬升 ----
print('\n== 规则：bhi(5-7.8kHz抬升) 单阈值 ==')
bhi = F[:, NAMES.index('bhi')]
for thr in (1.0, 1.5, 2.0, 2.5, 3.0):
    keep = bhi >= thr
    cov = sum(1 for h in eval_set if np.any(np.abs(T[keep] - h) <= 0.35))
    fp = sum(1 for i in np.flatnonzero(keep)
             if np.min(np.abs(eval_set - T[i])) > 0.35 and np.min(np.abs(serve_set - T[i])) > 0.35)
    print('  bhi>=%.1f  保留 %3d  检测率 %2d/38  误报 %3d' % (thr, keep.sum(), cov, fp))

# ---- 逻辑回归 5 折 OOF ----
rng = np.random.RandomState(0)
idx = np.arange(len(y))
rng.shuffle(idx)
folds = np.array_split(idx, 5)
oof = np.zeros(len(y))
for k in range(5):
    te = folds[k]
    tr = np.concatenate([folds[j] for j in range(5) if j != k])
    w, mu, sd = fit_logreg(F[tr], y[tr])
    oof[te] = predict(F[te], w, mu, sd)
A = auc(oof[y == 1], oof[y == 0])
print('\n== 逻辑回归 5折 OOF AUC %.3f ==' % A)
w, mu, sd = fit_logreg(F, y)
for i in np.argsort(-np.abs(w[1:]))[:10]:
    print('  %-10s %+.3f' % (NAMES[i], w[1 + i]))

print('\n%6s %6s %10s %8s %9s' % ('阈值', '保留', '检测率(拍)', '误报', '误报率'))
best = None
for thr in np.arange(0.05, 0.97, 0.02):
    keep = oof >= thr
    if keep.sum() < 1:
        continue
    cov = sum(1 for h in eval_set if np.any(np.abs(T[keep] - h) <= 0.35))
    fp = sum(1 for i in np.flatnonzero(keep)
             if np.min(np.abs(eval_set - T[i])) > 0.35 and np.min(np.abs(serve_set - T[i])) > 0.35)
    flag = ''
    if cov == len(eval_set) and fp == 0:
        flag = '  << 达标'
        best = (thr, cov, fp, int(keep.sum()))
    print('%6.2f %6d %8d/%d %8d %8.1f%%%s' % (thr, keep.sum(), cov, len(eval_set), fp,
                                               100 * fp / keep.sum(), flag))
print('\n达标配置:', best)
np.save('sig/c5_oof.npy', oof)

print('\n== 未被覆盖的拍 ==')
for h in eval_set:
    d = np.abs(T - h)
    if d.min() > 0.35:
        j = int(np.argmin(d))
        print('  拍 %.2f 最近事件 %+.2fs  分数 %.2f  bhi %.2f  punch %.0f'
              % (h, T[j] - h, oof[j], F[j, NAMES.index('bhi')], F[j, NAMES.index('punch')]))
