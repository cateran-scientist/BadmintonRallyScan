"""回声检验：击球之后 0.3~3 秒内的候选，是不是本体强度的衰减回声？

如果成立，规则就是：检测到一个击球后，抑制其后 N 秒内的候选
（因为那都是回声），这样能大幅降低误报而不伤真拍（真拍间隔 ≥0.5s）。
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

z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; DUR = z['dur']; DEC = z['decay']; SHP = z['sharp']
distA = z['distA']

body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True

print('=== 击球本体之后 0.3~3.0s 内的候选：峰值电平相对本体的比例 ===')
ratios = []
for i in np.flatnonzero(body):
    t0 = TP[i]
    nxt = [h for h in A if 0.30 < h - t0 < 3.0]      # 排除下一拍本体
    nxt_t = min(nxt) if nxt else 99
    m = (TP > t0 + 0.30) & (TP < min(t0 + 3.0, nxt_t - 0.10))
    for j in np.flatnonzero(m):
        ratios.append((float(TP[j] - t0), float(LEVEL[j] / max(LEVEL[i], 1e-9))))
ratios = np.array(ratios)
if len(ratios):
    print('  样本 %d 个' % len(ratios))
    for lo, hi in ((0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0)):
        m = (ratios[:, 0] >= lo) & (ratios[:, 0] < hi)
        if m.sum():
            print('  延迟 %.1f-%.1fs  n=%3d  峰值比 中位 %.2f  p90 %.2f'
                  % (lo, hi, int(m.sum()), np.median(ratios[m, 1]), np.percentile(ratios[m, 1], 90)))

print()
print('=== 反向：所有「响的远处候选」（level>=0.06, 距最近击球>1.2s）都是回声吗？ ===')
far_strong = np.flatnonzero((~body) & (distA > 1.2) & (LEVEL >= 0.06))
print('  共 %d 个' % len(far_strong))
# 每个的前一个击球本体
prev_body_level = []
prev_delay = []
for i in far_strong:
    cand = np.flatnonzero(body & (TP < TP[i]))
    if len(cand) == 0:
        continue
    j = cand[-1]
    prev_body_level.append(LEVEL[j])
    prev_delay.append(TP[i] - TP[j])
prev_body_level = np.array(prev_body_level); prev_delay = np.array(prev_delay)
if len(prev_delay):
    ratio = np.array([LEVEL[i] for i in far_strong[:len(prev_delay)]]) / np.maximum(prev_body_level, 1e-9)
    print('  相对前一个击球本体的峰值比: 中位 %.2f  p10 %.2f  p90 %.2f'
          % (np.median(ratio), np.percentile(ratio, 10), np.percentile(ratio, 90)))
    print('  延迟中位 %.2f s' % np.median(prev_delay))
    print('  比例 <0.5 的: %d/%d (%.0f%%)'
          % (int((ratio < 0.5).sum()), len(ratio), 100 * (ratio < 0.5).sum() / len(ratio)))

print()
print('=== 关键检验：击球本体 vs 远处强干扰 的峰值电平，直接比 ===')
print('  击球本体: p10 %.3f p25 %.3f 中位 %.3f p75 %.3f'
      % tuple(np.percentile(LEVEL[body], [10, 25, 50, 75])))
print('  远处强干扰(level>=0.06): 中位 %.3f' % np.median(LEVEL[far_strong]) if len(far_strong) else 0)

print()
print('=== 「本体后抑制」规则的效果模拟 ===')
print('  规则：按峰值从强到弱贪心选点，选中后抑制其后 X 秒内的候选')
for X in (0.0, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5):
    order = np.argsort(-LEVEL)
    taken = np.zeros(len(TP), bool)
    picked = []
    for i in order:
        if taken[i]:
            continue
        picked.append(i)
        if X > 0:
            taken |= (np.abs(TP - TP[i]) < X) & (TP >= TP[i])
    sel_t = TP[taken | np.isin(np.arange(len(TP)), picked)]
    tp = sum(1 for a in A if np.min(np.abs(sel_t - a)) <= 0.30)
    good = sum(1 for t in sel_t if np.min(np.abs(A - t)) <= 0.30)
    print('  抑制 %.1fs → 检出 %3d  检测率 %5.1f%%  可信度 %5.1f%%  误报 %4d'
          % (X, len(sel_t), 100 * tp / len(A), 100 * good / max(1, len(sel_t)), len(sel_t) - good))
