# -*- coding: utf-8 -*-
"""干净段声纹 v9：时域模板互相关 + 频域特征联合。

思路：击球声是一个 10-30ms 的精确脉冲形状（球拍撞击的瞬态），
摩擦声/落地声/人声都模仿不了这个形状。所以把已知击球的波形当模板，
用归一化互相关在音频上滑动匹配 —— 这才是「声纹识别」的本来做法。

标签：击球本体 = 每拍最强事件；负样本 = 远离所有拍的事件。
"""
import json
import wave

import numpy as np

SR = 16000
T_END = 170.0
WIN, HOP = 512, 128

st = json.load(open('app_state.json', encoding='utf-8'))
ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
H = np.array(sorted(float(h) for h in ent['hits']))
R = [(float(a), float(b)) for a, b in ent['manual']]
firsts = set()
for a, b in R:
    c = [h for h in H if a - 0.3 <= h <= b + 0.3]
    if c:
        firsts.add(round(min(c), 3))
eval_set = np.array([h for h in H if h <= T_END and round(h, 3) not in firsts])
serve_set = np.array([h for h in H if h <= T_END and round(h, 3) in firsts])


def load_wav(path):
    with wave.open(path, 'rb') as w:
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
    return x / 32768.0


x = load_wav('sig/seg0_200s.wav')
x = x / (np.abs(x).max() + 1e-9)
NSEG = int(T_END * SR)

F = np.load('sig/c5_feats.npy')
T = np.load('sig/c5_ev_t.npy')
core = np.load('sig/c5_core.npy')
NAMES = ['snr', 'rise', 'fall', 'dur', 'punch', 'pre_q', 'ring', 'centroid', 'slope', 'lohi', 'hfr',
         'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bstd'] + ['b%d' % i for i in range(24)]
iBHI = NAMES.index('bhi')

# ---------- 模板：从击球本体抽时域波形 ----------
HALF = 768            # ±48ms
tpl_idx = []
for i in np.flatnonzero(core):
    c = int(round(T[i] * SR))
    if c - HALF >= 0 and c + HALF < len(x):
        tpl_idx.append(c)
print('模板数 %d' % len(tpl_idx))

seg = np.stack([x[c - HALF:c + HALF] for c in tpl_idx])
seg = seg - seg.mean(1, keepdims=True)
nrm = np.linalg.norm(seg, axis=1, keepdims=True)
seg = seg / np.maximum(nrm, 1e-9)

# ---------- FFT 互相关 ----------
audio = np.zeros(NSEG + 2 * HALF)
audio[:NSEG] = x[:NSEG]
A = np.fft.rfft(audio)
n = 2 ** int(np.ceil(np.log2(len(audio) + 2 * HALF)))
A = np.fft.rfft(audio, n)
best_corr = np.full(len(T), -1.0)
best_corr2 = np.full(len(T), -1.0)
for k in range(len(tpl_idx)):
    Tp = np.fft.rfft(seg[k][::-1], n)
    c = np.fft.irfft(A * Tp, n)[:NSEG]
    # 归一化（局部能量）
    e = np.convolve(audio ** 2, np.ones(2 * HALF), mode='same')[:NSEG]
    c = c / np.sqrt(np.maximum(e, 1e-12))
    for i, ti in enumerate(T):
        j = int(round(ti * SR))
        if 0 <= j < NSEG:
            v = c[max(0, j - 96):j + 97]
            m1 = v.max()
            if m1 > best_corr[i]:
                best_corr2[i] = best_corr[i]
                best_corr[i] = m1
            else:
                best_corr2[i] = max(best_corr2[i], m1)
print('互相关完成')

neg = ~core & ~np.isin(np.arange(len(T)), np.flatnonzero(core))
# 远拍负样本：离所有拍 > 0.35
far = np.array([min(np.min(np.abs(eval_set - t)), np.min(np.abs(serve_set - t))) > 0.35 for t in T])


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


y = core
print('\n== 单特征 AUC（击球本体 %d vs 远拍 %d）==' % (y.sum(), far.sum()))
res = []
for i, nm in enumerate(NAMES):
    res.append((abs(auc(F[y, i], F[far, i]) - 0.5), nm, auc(F[y, i], F[far, i])))
res.append((abs(auc(best_corr[y], best_corr[far]) - 0.5), 'xcorr', auc(best_corr[y], best_corr[far])))
res.append((abs(auc(best_corr2[y], best_corr2[far]) - 0.5), 'xcorr2', auc(best_corr2[y], best_corr2[far])))
for _, nm, a in sorted(res, reverse=True)[:14]:
    print('  %-10s AUC %.3f' % (nm, a))

print('\n击球本体 xcorr: 中位 %.3f  p10 %.3f' % (np.median(best_corr[y]), np.percentile(best_corr[y], 10)))
print('远拍     xcorr: 中位 %.3f  p90 %.3f  max %.3f'
      % (np.median(best_corr[far]), np.percentile(best_corr[far], 90), best_corr[far].max()))

# ---------- 组合打分：逻辑回归(带 xcorr) ----------
X = np.column_stack([F, best_corr, best_corr2])
y2 = core.astype(int)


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


# 训练集 = 击球本体 + 远拍；忽略击球附近的非本体事件
train_idx = np.flatnonzero(core | far)
loo = np.zeros(len(T))
for k in train_idx:
    tr = np.array([i for i in train_idx if i != k])
    w, mu, sd = fit_logreg(X[tr], y2[tr])
    loo[k] = predict(X[k:k + 1], w, mu, sd)[0]
print('\n== 逻辑回归(带互相关) 留一 AUC %.3f ==' % auc(loo[core], loo[far]))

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
np.save('sig/c9_loo.npy', loo)
np.save('sig/c9_xcorr.npy', best_corr)
