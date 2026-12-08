# -*- coding: utf-8 -*-
"""色度指纹优化 4 · 白化强度收缩（防过拟合）+ 稳健 σ（人标真值，5 折 CV）

opt2/opt3 的教训：逐维白化在「同一批对」上拟合 σ 会明显偏乐观（68 个参数 ← 154 对）。
本脚本加**收缩**：w_i = 1/(σ_i² + λ·mean(σ²))，λ=0 纯白化，λ→∞ 退化成普通欧氏；
另试 σ 用 MAD（抗离群）代替标准差。一律按段分折做 CV。
"""
import json, math
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; MEAN = z['mean']; CONF = z['conf']
NS = 34; D = NS * 2
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
LN = json.load(open(ROOT / 'labels' / ('identity_labels_ylp640_256.json'), encoding='utf-8'))['data']['names']

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < 12: continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs): sx['sid'] = i
NF = 5
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0); Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


FP = np.zeros((len(segs), D), np.float32)
for sx in segs:
    ks = sx['ks']
    V = MEAN[ks].reshape(len(ks), D)
    Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
    Vf = np.where(Wc > 0, V, np.nan)
    cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
    FP[sx['sid']] = wmedian_cols(np.where(Wc > 0, V, cm), Wc)

# 去掉「完全稳定」的维度（σ≈0）避免 1/σ² 爆炸：地板 0.05
FLOOR = 0.05


def weights_sigma(sig2, lam):
    s2 = sig2.mean()
    return 1.0 / (sig2 + lam * s2 + FLOOR ** 2)


def evaluate(w, folds=None):
    d = lambda a, b: float(np.sqrt((((FP[a['sid']] - FP[b['sid']]) ** 2) * w).sum()))
    A = np.array([d(a, b) for (a, b) in intra])
    B = np.array([d(a, b) for (a, b) in inter])
    auc = float((B[:, None] > A[None, :]).mean())
    best = (9, 0)
    ths = np.linspace(A.min() * 0.5, B.max(), 400)
    for th in ths:
        e = ((A > th).mean() + (B <= th).mean()) / 2
        if e < best[0]: best = (e, th)
    return auc, 100 * best[0], best[1], A, B


def evaluate_cv(estimator, lam):
    allA, allB, aucs = [], [], []
    for k in range(NF):
        tr = [FP[a['sid']] - FP[b['sid']] for (a, b) in intra if fold[a['sid']] != k and fold[b['sid']] != k]
        S = np.stack(tr)
        if estimator == 'std':
            sig2 = (S ** 2).mean(0)
        else:  # mad
            sig2 = (1.4826 * np.median(np.abs(S - np.median(S, 0)), 0)) ** 2
        w = weights_sigma(sig2, lam)
        d = lambda a, b: float(np.sqrt((((FP[a['sid']] - FP[b['sid']]) ** 2) * w).sum()))
        A = [d(a, b) for (a, b) in intra if fold[a['sid']] == k and fold[b['sid']] == k]
        B = [d(a, b) for (a, b) in inter if fold[a['sid']] == k and fold[b['sid']] == k]
        allA += A; allB += B
        if len(A) >= 3 and len(B) >= 3:
            a2 = np.array(A); b2 = np.array(B)
            aucs.append(float((b2[:, None] > a2[None, :]).mean()))
    A = np.array(allA); B = np.array(allB)
    auc = float((B[:, None] > A[None, :]).mean())
    best = (9, 0)
    for th in np.linspace(A.min() * 0.5, B.max(), 400):
        e = ((A > th).mean() + (B <= th).mean()) / 2
        if e < best[0]: best = (e, th)
    return auc, 100 * best[0], best[1], ' '.join('%.3f' % x for x in aucs), np.percentile(A, 95), A.max(), B.min()


print('=== 夹角基线（无参数）===')
nu = np.array([np.linalg.norm(FP[i]) for i in range(len(segs))])
A = []; B = []
for (a, b) in intra:
    c = float(FP[a['sid']] @ FP[b['sid']]) / (nu[a['sid']] * nu[b['sid']])
    A.append(math.degrees(math.acos(max(-1, min(1, c)))))
for (a, b) in inter:
    c = float(FP[a['sid']] @ FP[b['sid']]) / (nu[a['sid']] * nu[b['sid']])
    B.append(math.degrees(math.acos(max(-1, min(1, c)))))
A = np.array(A); B = np.array(B)
best = (9, 0)
for th in np.arange(20, 70, 0.5):
    e = ((A > th).mean() + (B <= th).mean()) / 2
    if e < best[0]: best = (e, th)
print('  全量 AUC %.3f EER %.1f%% 阈 %.1f° | 同人p95 %.1f 最大 %.1f 异人最小 %.1f'
      % (float((B[:, None] > A[None, :]).mean()), 100 * best[0], best[1],
         np.percentile(A, 95), A.max(), B.min()))
print('  5 折（每折内算 AUC）: ', end='')
for k in range(NF):
    a2 = [x for (x, (a, b)) in zip(A, intra) if fold[a['sid']] == k and fold[b['sid']] == k]
    b2 = [x for (x, (a, b)) in zip(B, inter) if fold[a['sid']] == k and fold[b['sid']] == k]
    a2 = np.array(a2); b2 = np.array(b2)
    print('%.3f ' % (float((b2[:, None] > a2[None, :]).mean()) if len(a2) else np.nan), end='')
print()

print('\n=== 白化 + 收缩 λ（σ=std / MAD），5 折合并 ===')
print('%-6s %-5s %-8s %-8s %-8s %-8s %-10s %-10s' % ('σ', 'λ', 'AUC', 'EER%', '阈', '同人p95', '同人最大', '异人最小'))
for est in ('std', 'mad'):
    for lam in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 3.0, 1000.0):
        auc, eer, th, folds, a95, amax, bmin = evaluate_cv(est, lam)
        print('%-6s %-5.2f %-8.3f %-8.1f %-8.2f %-8.2f %-10.2f %-10.2f'
              % (est, lam, auc, eer, th, a95, amax, bmin))

print('\n=== 单看某折（最难那折）诊断 ===')
for k in range(NF):
    ai = [(a, b) for (a, b) in intra if fold[a['sid']] == k and fold[b['sid']] == k]
    bi = [(a, b) for (a, b) in inter if fold[a['sid']] == k and fold[b['sid']] == k]
    if not ai or not bi: continue
    tr = [FP[a['sid']] - FP[b['sid']] for (a, b) in intra if fold[a['sid']] != k and fold[b['sid']] != k]
    S = np.stack(tr); w = weights_sigma((S ** 2).mean(0), 0.3)
    d = lambda a, b: float(np.sqrt((((FP[a['sid']] - FP[b['sid']]) ** 2) * w).sum()))
    A2 = np.array([d(a, b) for (a, b) in ai]); B2 = np.array([d(a, b) for (a, b) in bi])
    auc = float((B2[:, None] > A2[None, :]).mean())
    print('  折%d：同人 %d 异人 %d AUC %.3f | 最难的异人：%s'
          % (k, len(ai), len(bi), auc,
             ', '.join('#%d/%s vs #%d/%s %.2f' % (a['tid'], LN[a['who']], b['tid'], LN[b['who']], x)
                       for x, (a, b) in sorted(zip(B2, bi))[:2])))
