"""用「频谱形状模板」直接做分类（不靠机器学习，纯模板匹配 + 阈值）。

思路：击球声有稳定的谱形。把 41 个击球本体的谱形求平均得到模板，
然后给每个候选算与模板的相似度，取最相似的那个模板（最近邻模板匹配）。

这比逻辑回归更不容易过拟合（41 个样本，31 维特征必然过拟合）。
"""
import json
import numpy as np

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
TP = z['t']; LEVEL = z['level']; DUR = z['dur']; DEC = z['decay']; SHP = z['sharp']
BANDS = z['bands']; distA = z['distA']

serves = []
for r in M:
    c = H[(H >= r[0] - 0.3) & (H <= r[0] + 0.8)]
    if len(c):
        serves.append(float(c[0]))
serves = np.array(serves)
eval_hits = np.array([a for a in A if not any(abs(a - s) < 0.35 for s in serves)])

body = np.zeros(len(TP), bool)
for i, a in enumerate(A):
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True
far = (~body) & (distA > 1.2)

# ---- 谱形归一化 ----
def norm(b):
    v = b - b.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


SP = np.array([norm(BANDS[i]) for i in range(len(TP))])

# 模板库：击球本体 + 球落 + 远处干扰（负模板）
tpl_body = SP[body]
tpl_far = SP[far]

print('模板：击球 %d，远处干扰 %d' % (len(tpl_body), len(tpl_far)))

sim_body = (SP @ tpl_body.T).max(1)      # 与最相似的击球模板
sim_far = (SP @ tpl_far.T).max(1) if len(tpl_far) else np.zeros(len(SP))

print()
print('=== 「与击球模板的最大相似度」的分布 ===')
print('  击球本体: p10 %.3f 中位 %.3f p90 %.3f' % tuple(np.percentile(sim_body[body], [10, 50, 90])))
print('  远处干扰: p10 %.3f 中位 %.3f p90 %.3f' % tuple(np.percentile(sim_far[far], [10, 50, 90])))

print()
print('=== 相似度阈值扫描（+ 峰值门槛）===')
print('  sim>=  lvl>=   检出  检测率   可信度   误报')
best = []
for sth in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98):
    for lth in (0.0, 0.03, 0.05, 0.07, 0.09):
        m = (sim_body >= sth) & (LEVEL >= lth)
        sel_t = TP[m]
        if len(sel_t) == 0:
            continue
        tp = sum(1 for a in eval_hits if np.min(np.abs(sel_t - a)) <= 0.30)
        good = sum(1 for t in sel_t if np.min(np.abs(A - t)) <= 0.30)
        rec = tp / len(eval_hits); prec = good / len(sel_t)
        best.append((rec, prec, sth, lth, len(sel_t), len(sel_t) - good))
best.sort(key=lambda z: (-z[0], -z[1]))
for r, p, sth, lth, n, fp in best[:20]:
    print('  %.2f   %.2f   %4d  %5.1f%%  %5.1f%%  %4d' % (sth, lth, n, 100 * r, 100 * p, fp))

print()
print('=== 可信度门槛下的最高检测率 ===')
for pt in (0.5, 0.8, 0.9, 0.95, 0.99):
    ok = [x for x in best if x[1] >= pt]
    if ok:
        b = max(ok, key=lambda z: z[0])
        print('  可信度≥%.0f%%: 最高检测率 %.1f%% (sim>=%.2f lvl>=%.2f, 误报%d)'
              % (100 * pt, 100 * b[0], b[2], b[3], b[5]))
    else:
        print('  可信度≥%.0f%%: 达不到' % (100 * pt))

print()
print('=== 反向检验：击球本体里相似度最低的（模板法会漏掉谁）===')
sbi = sim_body[body]
o = np.argsort(sbi)
bidx = np.flatnonzero(body)
for k in o[:8]:
    i = bidx[k]
    print('  t=%7.2f sim=%.3f lvl=%.3f dur=%.1fms 距最近人标 %.2fs'
          % (TP[i], sbi[k], LEVEL[i], DUR[i], distA[i]))
