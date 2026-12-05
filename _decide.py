"""决定性实验：纯音频击球检测器，严格时间分割训练/测试。

训练集 = 前 85 秒的击球本体 + 远处干扰
测试集 = 后 85 秒（完全不参与训练）

特征全部来自物理量：
  响度类：峰值电平、RMS、抬升量
  时域类：持续时间、衰减时间、起振时间、峰前后能量比
  频谱类：质心、平坦度、高低频占比、20 段 log 频带谱形

目标（用户）：检测率 >99%（41 拍非发球），可信度 >99%（误报 <1%）
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0
SPLIT = 85.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
H = H[H < CLEAN_END]
L = np.array(sorted(float(x) for x in d.get('landings') or []))
L = L[L < CLEAN_END]
M = [r for r in (d.get('manual') or []) if r[0] < CLEAN_END]

z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; DEC = z['decay']; DUR = z['dur']; SHP = z['sharp']
CEN = z['centroid']; FLT = z['flat']; HF = z['hf']; LF = z['lf']
DME = z['dmean']; DMAX = z['dmax']; RAMP = z['ramp']; BANDS = z['bands']
distA = z['distA']

# 发球
serves = []
for r in M:
    c = H[(H >= r[0] - 0.3) & (H <= r[0] + 0.8)]
    if len(c):
        serves.append(float(c[0]))
serves = np.array(serves)
eval_hits = np.array([a for a in A if not any(abs(a - s) < 0.35 for s in serves)])

# 击球本体（每拍最强候选）
body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True
far = (~body) & (distA > 1.2)

print('击球本体 %d，远处干扰 %d，评估集（非发球可闻）%d'
      % (int(body.sum()), int(far.sum()), len(eval_hits)))

# ---------------- 特征矩阵 ----------------
KEYS = ['level', 'decay', 'dur', 'sharp', 'centroid', 'flat', 'hf', 'lf', 'dmean', 'dmax', 'ramp']
cols = [LEVEL, DEC, DUR, SHP, CEN, FLT, HF, LF, DME, DMAX, RAMP]
X = np.column_stack(cols + [BANDS])

# ---------------- 逻辑回归 ----------------
def standardize(X, mu=None, sd=None):
    if mu is None:
        mu = X.mean(0); sd = X.std(0) + 1e-9
    return (X - mu) / sd, mu, sd


def fit_logreg(X, y, lam=1.0, iters=400):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    reg = np.r_[np.ones(X.shape[1]), 0.0]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) / len(X) + lam * reg * w / len(X)
        W = np.maximum(p * (1 - p), 1e-6)
        Hm = Xb.T @ (Xb * W[:, None]) / len(X) + lam * np.diag(reg) / len(X)
        try:
            step = np.linalg.solve(Hm + 1e-6 * np.eye(len(Hm)), g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    v = s[o]; i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(1, n0 * n1) if n1 and n0 else .5


# 训练集：前半段（<85s）的击球本体 + 远处干扰
tr = (TP < SPLIT) & (body | far)
te = (TP >= SPLIT) & (body | far)
print('训练：正 %d 负 %d   测试：正 %d 负 %d'
      % (int((tr & body).sum()), int((tr & far).sum()), int((te & body).sum()), int((te & far).sum())))

print()
print('=== 时间分割训练/测试 ===')
for lam in (0.3, 1.0, 3.0, 10.0, 30.0):
    Xs, mu, sd = standardize(X[tr])
    w = fit_logreg(Xs, body[tr].astype(float), lam=lam)
    st_all = 1 / (1 + np.exp(-np.clip(np.hstack([X, np.ones((len(X), 1))]) @ w, -30, 30)))
    st_ = st_all[te]
    # 测试集 AUC（只看本体 vs 远处）
    m = (body | far)[te]
    a_te = auc(st_[m], body[te][m].astype(float))
    # 全段打分
    sa = st_all
    rows = []
    for th in np.unique(np.round(sa, 4)):
        if th <= 0.02:
            continue
        sel = sa >= th
        sel_t = TP[sel]
        if len(sel_t) == 0:
            continue
        tp = sum(1 for a in eval_hits if np.min(np.abs(sel_t - a)) <= 0.30)
        good = sum(1 for t in sel_t if np.min(np.abs(A - t)) <= 0.30)
        rec = tp / len(eval_hits); prec = good / len(sel_t)
        rows.append((rec, prec, th, len(sel_t), len(sel_t) - good))
    rows.sort(key=lambda z: (-z[0], -z[1]))
    print('  lam=%5.1f  测试AUC=%.3f' % (lam, a_te))
    for r, p, th, n, fp in rows[:2]:
        print('     阈值%.3f → 检出%3d 检测率%5.1f%% 可信度%5.1f%% 误报%3d'
              % (th, n, 100 * r, 100 * p, fp))
    for pt in (0.90, 0.95, 0.99):
        ok = [x for x in rows if x[1] >= pt]
        if ok:
            b = max(ok, key=lambda z: z[0])
            print('     可信度≥%.0f%% → 最高检测率 %.1f%% (误报%d)' % (100 * pt, 100 * b[0], b[4]))
        else:
            print('     可信度≥%.0f%% → 达不到' % (100 * pt))

# ---------------- 只用最强单一特征能做到什么 ----------------
print()
print('=== 单特征最优（用整段打分，检测率/可信度权衡）===')
for ki, kn in enumerate(KEYS):
    v = X[:, ki]
    best = None
    for th in np.unique(np.round(v, 4)):
        sel = v >= th
        sel_t = TP[sel]
        if len(sel_t) == 0:
            continue
        tp = sum(1 for a in eval_hits if np.min(np.abs(sel_t - a)) <= 0.30)
        good = sum(1 for t in sel_t if np.min(np.abs(A - t)) <= 0.30)
        rec = tp / len(eval_hits); prec = good / len(sel_t)
        if rec >= 0.90:
            if best is None or prec > best[0]:
                best = (prec, rec, th, len(sel_t) - good)
    if best:
        print('  %-10s 检测率≥90%% 时可信度最高 %.1f%% (阈值%.3f, 误报%d)'
              % (kn, 100 * best[0], best[2], best[3]))
