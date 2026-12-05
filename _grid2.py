"""最终判据设计：把「响度」和「持续时间」联合起来看。

先前的认知修正：
  - 击球本体 dur 中位 14ms，远处干扰 26ms → dur 单独不够
  - 但远处干扰里有 219/321 个是「极短(<40ms) 且 很轻(峰值0.034)」→ 那是噪声
  - 击球本体峰值中位 0.075，是噪声的 2 倍以上

所以真正的判别可能是：峰值电平（响度）为主 + dur 为辅。
重新验证，并做「响度 × 持续时间」二维表。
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
DME = z['dmean']; DMAX = z['dmax']; RAMP = z['ramp']; BANDS = z['bands']
is_far = z['is_far']; distA = z['distA']

serves = []
for r in M:
    c = H[(H >= r[0] - 0.3) & (H <= r[0] + 0.8)]
    if len(c):
        serves.append(float(c[0]))
serves = np.array(serves)
eval_hits = np.array([a for a in A if not any(abs(a - s) < 0.35 for s in serves)])

body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True

print('=== 击球本体 的峰值电平分布 ===')
print('  p5 %.3f  p10 %.3f  p25 %.3f  中位 %.3f  p75 %.3f  p90 %.3f'
      % tuple(np.percentile(LEVEL[body], [5, 10, 25, 50, 75, 90])))
print('=== 远处干扰 的峰值电平分布 ===')
print('  p5 %.3f  p10 %.3f  p25 %.3f  中位 %.3f  p75 %.3f  p90 %.3f'
      % tuple(np.percentile(LEVEL[is_far], [5, 10, 25, 50, 75, 90])))

print()
print('=== 二维表：峰值电平 × 持续时间 ===')
lv_bins = [0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.2]
du_bins = [0, 15, 30, 60, 120, 1e9]
print('  格子          击球本体  远处干扰   纯度')
for i in range(len(lv_bins) - 1):
    for j in range(len(du_bins) - 1):
        m = (LEVEL >= lv_bins[i]) & (LEVEL < lv_bins[i + 1]) & \
            (DUR >= du_bins[j]) & (DUR < du_bins[j + 1])
        nb = int((m & body).sum()); nf_ = int((m & is_far).sum())
        if nb + nf_ < 3:
            continue
        print('  lvl%.2f-%.2f dur%3.0f-%4.0f  %4d     %4d    %5.1f%%'
              % (lv_bins[i], lv_bins[i + 1], du_bins[j], du_bins[j + 1], nb, nf_,
                 100 * nb / max(1, nb + nf_)))

print()
print('=== 规则搜索（level 阈值 × dur 阈值），看帕累托 ===')
res = []
for lv in np.arange(0.01, 0.13, 0.005):
    for du in (20, 30, 40, 60, 80, 120, 1e9):
        m = LEVEL >= lv
        if du < 1e8:
            m &= DUR <= du
        sel_t = TP[m]
        if len(sel_t) == 0:
            continue
        tp_hits = sum(1 for a in eval_hits if np.min(np.abs(sel_t - a)) <= 0.30)
        good = sum(1 for t in sel_t if np.min(np.abs(A - t)) <= 0.30)
        rec = tp_hits / len(eval_hits)
        prec = good / len(sel_t)
        res.append((rec, prec, lv, du, len(sel_t), len(sel_t) - good))
res.sort(key=lambda z: (-z[0], -z[1]))
print('  level   dur    检出  检测率   可信度   误报')
for r, p, lv, du, n, fp in res[:15]:
    print('  %.3f  %6.0f  %4d  %5.1f%%  %5.1f%%  %4d' % (lv, du, n, 100 * r, 100 * p, fp))

print()
print('=== 可信度门槛下的最高检测率 ===')
for pt in (0.5, 0.8, 0.9, 0.95, 0.99):
    ok = [x for x in res if x[1] >= pt]
    if ok:
        b = max(ok, key=lambda z: z[0])
        print('  可信度≥%.0f%%: 最高检测率 %.1f%%（level≥%.3f dur≤%.0f, 误报%d）'
              % (100 * pt, 100 * b[0], b[2], b[3], b[5]))
    else:
        print('  可信度≥%.0f%%: 达不到' % (100 * pt))
