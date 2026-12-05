# -*- coding: utf-8 -*-
"""干净段声纹 v7：干净标签 + 精简特征 + 视频交叉核对误报。

标签修正：
  正样本 = 每拍 ±0.35s 内最强（bhi 最大）的那一个事件 = 击球本体
  负样本 = 离所有击球 > 0.35s 的事件
  忽略   = 击球附近但不是最强的（多半是击球伴随的鞋声/落地声）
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
iBHI = NAMES.index('bhi')
iSNR = NAMES.index('snr')

# ---------- 干净标签 ----------
core = np.zeros(len(T), bool)     # 击球本体
for h in list(eval_set) + list(serve_set):
    near = np.flatnonzero(np.abs(T - h) <= 0.35)
    if len(near):
        core[near[np.argmax(F[near, iBHI])]] = True
neg = ~pos & ~pos_serve          # 远离所有击球
print('事件 %d：击球本体 %d（拍 %d），远拍负样本 %d，忽略 %d'
      % (len(T), core.sum(), len(eval_set) + len(serve_set), neg.sum(),
         len(T) - core.sum() - neg.sum()))

y = core.astype(int)
USE = ['snr', 'rise', 'fall', 'punch', 'pre_q', 'centroid', 'slope', 'lohi', 'hfr',
       'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo'] + ['b%d' % i for i in range(24)]
cols = [NAMES.index(n) for n in USE]
X = F[:, cols]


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


print('\n== 单特征 AUC（击球本体 vs 远拍）==')
au = []
for k, nm in enumerate(USE):
    a = auc(X[y == 1, k], X[y == 0, k])
    au.append((abs(a - 0.5), nm, a))
for _, nm, a in sorted(au, reverse=True)[:12]:
    print('  %-10s AUC %.3f' % (nm, a))


def fit_logreg(Xtr, ytr, lam=2.0, iters=60):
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


# 多折 OOF（正样本只有 45 个，用 leave-one-out 更稳）
loo = np.zeros(len(y))
for k in range(len(y)):
    tr = np.ones(len(y), bool)
    tr[k] = False
    w, mu, sd = fit_logreg(X[tr], y[tr])
    loo[k] = predict(X[k:k + 1], w, mu, sd)[0]
A = auc(loo[y == 1], loo[y == 0])
print('\n== 逻辑回归 留一 AUC %.3f ==' % A)
w, mu, sd = fit_logreg(X, y)
for k in np.argsort(-np.abs(w[1:]))[:10]:
    print('  %-10s %+.3f' % (USE[k], w[1 + k]))

print('\n%6s %6s %10s %8s %9s' % ('阈值', '保留', '检测率(拍)', '误报', '误报率'))
best = None
for thr in np.arange(0.05, 0.97, 0.02):
    keep = loo >= thr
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
np.save('sig/c5_loo.npy', loo)
np.save('sig/c5_core.npy', core)

print('\n== 误报事件中「离击球最远但分数最高」的 15 个（需视频核对是否真击球）==')
fp_idx = [i for i in np.flatnonzero(loo >= 0.5)
          if np.min(np.abs(eval_set - T[i])) > 0.35 and np.min(np.abs(serve_set - T[i])) > 0.35]
fp_idx = sorted(fp_idx, key=lambda i: -loo[i])[:15]
for i in fp_idx:
    d = min(np.min(np.abs(eval_set - T[i])), np.min(np.abs(serve_set - T[i])))
    print('  t=%.2f 分数%.2f 离最近击球%.2fs  bhi%.1f punch%.0f snr%.1f'
          % (T[i], loo[i], d, F[i, iBHI], F[i, NAMES.index('punch')], F[i, iSNR]))
np.save('sig/c5_fp_top.npy', np.array(fp_idx))
