"""用纯化正样本重训分类器 + 5折时间分组交叉验证。

正样本 = 45 拍可闻击球附近 dmax 最大的候选（击球本体）
负样本 = 其余 1743 个候选

输出：给定检测率目标下能达到的最高可信度。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
H = H[H < CLEAN_END]
L = np.array(sorted(float(x) for x in d.get('landings') or []))
L = L[L < CLEAN_END]
M = d.get('manual') or []

z = np.load('sig/candfeat.npz', allow_pickle=True)
T = z['t']; mask = z['mask']
KEYS = ['dmax', 'dmean', 'centroid', 'flat', 'hf', 'lf', 'rise_ms', 'dur_ms', 'sharp', 'level', 'env_peak']
X = np.column_stack([z[k] for k in KEYS])
BAND = z['bands']
y = mask.astype(float)

# 加上频带抬升谱（20 维）
X = np.hstack([X, BAND])
print('特征矩阵 %s  正 %d  负 %d' % (X.shape, int(y.sum()), int((1 - y).sum())))


def standardize(X, mu=None, sd=None):
    if mu is None:
        mu = X.mean(0); sd = X.std(0) + 1e-9
    return (X - mu) / sd, mu, sd


def fit_logreg(X, y, lam=0.3, iters=200):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    reg = np.r_[np.ones(X.shape[1]), 0.0]
    for _ in range(iters):
        z = Xb @ w
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (p - y) / len(X) + lam * reg * w / len(X)
        W = np.maximum(p * (1 - p), 1e-6)
        Hm = Xb.T @ (Xb * W[:, None]) / len(X) + lam * np.diag(reg) / len(X)
        try:
            step = np.linalg.solve(Hm + 1e-6 * np.eye(len(Hm)), g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def auc(scores, y):
    order = np.argsort(scores)
    r = np.empty(len(scores)); r[order] = np.arange(1, len(scores) + 1)
    s = scores[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return .5
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


# 5 折：按时间顺序分块（防止相邻候选泄漏到训练集）
nf = 5
fold = np.zeros(len(y), int)
order = np.argsort(T)
for i, idx in enumerate(order):
    fold[idx] = min(nf - 1, int(i * nf / len(order)))

print()
print('=== 5折交叉验证（按时间分块）===')
for lam in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
    oof = np.zeros(len(y))
    for k in range(nf):
        tr, te = fold != k, fold == k
        Xs, mu, sd = standardize(X[tr])
        w = fit_logreg(Xs, y[tr], lam=lam)
        Xt, _, _ = standardize(X[te], mu, sd)
        oof[te] = 1 / (1 + np.exp(-np.clip(np.hstack([Xt, np.ones((len(Xt), 1))]) @ w, -30, 30)))
    a = auc(oof, y)
    # 目标：检测率 99%（45 拍里 44 拍以上）
    best = None
    for th in np.unique(np.round(oof, 4)):
        if th <= 0.02:
            continue
        sel = oof >= th
        tp = int((sel & (y == 1)).sum()); fp = int((sel & (y == 0)).sum())
        rec = tp / max(1, y.sum()); prec = tp / max(1, tp + fp)
        if best is None or (rec > best[0] + 1e-9) or (abs(rec - best[0]) < 1e-9 and prec > best[1]):
            best = (rec, prec, th, tp, fp)
    if best:
        print('  lam=%5.2f  AUC=%.3f  最高检测率 %.1f%% (TP=%d FP=%d) 可信度 %.1f%%'
              % (lam, a, 100 * best[0], best[3], best[4], 100 * best[1]))
    # 在检测率 >=95% 的前提下最高可信度
    b95 = None
    for th in np.unique(np.round(oof, 4)):
        sel = oof >= th
        tp = int((sel & (y == 1)).sum()); fp = int((sel & (y == 0)).sum())
        rec = tp / max(1, y.sum()); prec = tp / max(1, tp + fp)
        if rec >= 0.95 and (b95 is None or prec > b95[1]):
            b95 = (rec, prec, th, tp, fp)
    if b95:
        print('           检测率≥95%% 时：可信度 %.1f%%（阈值%.3f, TP=%d FP=%d）' % (100 * b95[1], b95[2], b95[3], b95[4]))
