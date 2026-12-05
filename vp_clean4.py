# -*- coding: utf-8 -*-
"""干净段声纹分析 v4：numpy 逻辑回归 + 特征增强 + 阈值扫描。

评估口径（用户验收）：
  检测率 = 38 拍里有多少拍附近(±0.35s)至少留下 1 个事件
  误报 = 保留事件里远离所有击球(>0.35s)的个数（发球附近的不算误报）
"""
import json

import numpy as np

F = np.load('sig/clean_feats.npy')
T = np.load('sig/clean_ev_t.npy')
pos = np.load('sig/clean_pos.npy')
pos_serve = np.load('sig/clean_pos_serve.npy')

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

names = ['snr', 'rise', 'fall', 'dur', 'centroid', 'flat', 'slope', 'lohi', 'hfr'] + \
        ['b%d' % i for i in range(24)]

# ---- 特征增强：抬升谱的形状特征 ----
B = F[:, 9:33]                       # 24 个频带抬升 dB
extra = np.column_stack([
    B.min(1),                         # 最小频带抬升（宽频瞬态的证据）
    np.percentile(B, 25, axis=1),
    B[:, 20:24].mean(1),             # 5-7.8kHz 平均抬升
    B[:, 0:6].mean(1),               # 180-700Hz 平均抬升
    B[:, 20:24].mean(1) - B[:, 0:6].mean(1),   # 高低差
    B[:, 14:20].mean(1),
    B.std(1),
])
X = np.hstack([F, extra])
enames = names + ['bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bmid', 'bstd']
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
    Z = (Xtr - mu) / sd
    Xb = np.hstack([np.ones((n, 1)), Z])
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


rng = np.random.RandomState(0)
idx = np.arange(len(y))
rng.shuffle(idx)
folds = np.array_split(idx, 5)
oof = np.zeros(len(y))
for k in range(5):
    te = folds[k]
    tr = np.concatenate([folds[j] for j in range(5) if j != k])
    w, mu, sd = fit_logreg(X[tr], y[tr])
    oof[te] = predict(X[te], w, mu, sd)

A = auc(oof[y == 1], oof[y == 0])
print('== 逻辑回归 5折 OOF AUC %.3f ==' % A)
w, mu, sd = fit_logreg(X, y)
order = np.argsort(-np.abs(w[1:]))
print('\n权重最大的特征:')
for i in order[:12]:
    print('  %-10s %+.3f' % (enames[i], w[1 + i]))

print('\n%6s %6s %10s %8s %9s' % ('阈值', '保留', '检测率(拍)', '误报', '误报率'))
best = None
for thr in np.arange(0.10, 0.96, 0.02):
    keep = oof >= thr
    if keep.sum() < 1:
        continue
    cov = sum(1 for h in eval_set if np.any(np.abs(T[keep] - h) <= 0.35))
    fp = sum(1 for i in np.flatnonzero(keep)
             if np.min(np.abs(eval_set - T[i])) > 0.35 and np.min(np.abs(serve_set - T[i])) > 0.35)
    rate = 100 * fp / keep.sum()
    flag = ''
    if cov == len(eval_set) and fp == 0:
        flag = '  << 达标'
        best = (thr, cov, fp, keep.sum())
    print('%6.2f %6d %8d/%d %8d %8.1f%%%s' % (thr, keep.sum(), cov, len(eval_set), fp, rate, flag))
print('\n达标配置:', best)

print('\n== 未覆盖的拍 ==')
for h in eval_set:
    d = np.abs(T - h)
    if d.min() > 0.35:
        print('  拍 %.2f  最近事件 %+.2fs (分数 %.2f)' % (h, T[np.argmin(d)] - h, oof[np.argmin(d)]))

# 误报事件清单（用较严阈值看）
keep = oof >= (best[0] if best else 0.5)
fp_idx = [i for i in np.flatnonzero(keep)
          if np.min(np.abs(eval_set - T[i])) > 0.35 and np.min(np.abs(serve_set - T[i])) > 0.35]
print('\n== 误报事件（前 20）==')
for i in fp_idx[:20]:
    print('  t=%.2f 分数%.2f  snr%.1f 高频抬升%.1f 低频抬升%.1f 质心%.0f'
          % (T[i], oof[i], X[i, 0], X[i, 30 + 3], X[i, 30 + 4], X[i, 4]))
np.save('sig/clean_oof.npy', oof)
