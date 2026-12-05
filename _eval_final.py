"""核心评估：纯音频检测器在「前170s 干净段」的检测率与可信度。

用户指标：
  检测率 = 检测到多少比例的人标事件（目标 >99%）
  可信度 = 报出的机标事件里有多少是真的（目标 >99%）
  排除每个回合的第一个击球（发球很轻）

策略：网格搜索「规则阈值」和「分类器」两条路，各出一张帕累托表。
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
M = [r for r in (d.get('manual') or []) if r[0] < CLEAN_END]

z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; DEC = z['decay']; DUR = z['dur']; SHP = z['sharp']
CEN = z['centroid']; FLT = z['flat']; HF = z['hf']; LF = z['lf']
DME = z['dmean']; DMAX = z['dmax']; RAMP = z['ramp']
BANDS = z['bands']

# ---- 发球（每回合第一拍）排除 ----
serves = []
for r in M:
    cand = H[(H >= r[0] - 0.3) & (H <= r[0] + 0.8)]
    if len(cand):
        serves.append(float(cand[0]))
serves = np.array(serves)
print('前170s 回合 %d，发球 %d 拍' % (len(M), len(serves)))

# 评估集：可闻击球中，剔除发球
eval_hits = np.array([a for a in A if not any(abs(a - s) < 0.35 for s in serves)])
print('评估集：可闻击球 %d 拍（去掉发球后 %d 拍）\n' % (len(A), len(eval_hits)))


def evaluate(sel_mask, name):
    """sel_mask: 选中的候选 → 返回 (检测率, 可信度, TP, FP)"""
    sel_t = TP[sel_mask]
    if len(sel_t) == 0:
        return 0.0, 0.0, 0, 0
    # 检测率：多少评估集击球附近有选中的候选
    tp_hits = 0
    for a in eval_hits:
        if np.min(np.abs(sel_t - a)) <= 0.30:
            tp_hits += 1
    # 可信度：选中的候选里，有多少落在任意人标击球附近
    good = 0
    for t in sel_t:
        if np.min(np.abs(A - t)) <= 0.30:
            good += 1
    rec = tp_hits / len(eval_hits)
    prec = good / len(sel_t)
    return rec, prec, tp_hits, len(sel_t) - good


print('=== 路线1：纯规则（阈值组合）===')
print('  level>  decay<  dur<   检出  检测率   可信度   误报数')
best = []
for lv in (0.02, 0.04, 0.06, 0.08):
    for dc in (40, 60, 100, 1e9):
        for du in (50, 80, 1e9):
            m = (LEVEL > lv) & (DEC < dc) & (DUR < du)
            r, p, th, fp = evaluate(m, 'rule')
            if th == 0:
                continue
            best.append((r, p, lv, dc, du, th, fp))
best.sort(key=lambda z: (-z[0], -z[1]))
for r, p, lv, dc, du, th, fp in best[:18]:
    print('  %.2f  %6.0f  %5.0f  %4d  %5.1f%%  %5.1f%%  %4d'
          % (lv, dc, du, th, 100 * r, 100 * p, fp))

print()
print('=== 路线2：分类器（逻辑回归，5折按时间分块）===')
FEAT = np.column_stack([LEVEL, DEC, DUR, SHP, CEN, FLT, HF, LF, DME, DMAX, RAMP, BANDS])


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


# 训练标签：只在「远处」和「击球本体」上训练（近邻回声不算负样本，会误伤）
is_far = z['is_far']
body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True
train_sel = body | is_far
ytr = body[train_sel].astype(float)
print('训练集：正 %d（击球本体），负 %d（远处干扰）' % (int(body.sum()), int(is_far.sum())))

nf = 5
fold = np.zeros(len(TP), int)
order = np.argsort(TP)
for i, idx in enumerate(order):
    fold[idx] = min(nf - 1, int(i * nf / len(order)))

for lam in (0.1, 0.3, 1.0, 3.0):
    oof = np.zeros(len(TP))
    for k in range(nf):
        tr = train_sel & (fold != k)
        te = fold == k
        Xs, mu, sd = standardize(FEAT[tr])
        w = fit_logreg(Xs, ytr[tr] if False else body[tr].astype(float), lam=lam)
        Xt, _, _ = standardize(FEAT[te], mu, sd)
        oof[te] = 1 / (1 + np.exp(-np.clip(np.hstack([Xt, np.ones((len(Xt), 1))]) @ w, -30, 30)))
    rows = []
    for th in np.unique(np.round(oof, 4)):
        if th <= 0.01:
            continue
        r, p, th_n, fp = evaluate(oof >= th, 'clf')
        if th_n:
            rows.append((r, p, th, th_n, fp))
    rows.sort(key=lambda z: (-z[0], -z[1]))
    print('  lam=%.1f 前3档:' % lam)
    for r, p, th, n, fp in rows[:3]:
        print('    阈值%.3f  检出%3d  检测率%5.1f%%  可信度%5.1f%%  误报%3d'
              % (th, n, 100 * r, 100 * p, fp))
    # 可信度>=90% 时最高检测率
    b = [x for x in rows if x[1] >= 0.90]
    if b:
        b.sort(key=lambda z: -z[0])
        print('    可信度≥90%% 时最高检测率 %.1f%%（误报 %d）' % (100 * b[0][0], b[0][4]))
    b = [x for x in rows if x[1] >= 0.99]
    if b:
        b.sort(key=lambda z: -z[0])
        print('    可信度≥99%% 时最高检测率 %.1f%%（误报 %d）' % (100 * b[0][0], b[0][4]))
