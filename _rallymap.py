"""关键验证：562 个候选里的「远处干扰」，是不是其实落在比赛回合内？

如果它们大多落在回合内 + 波形像击球 → 说明是漏标的真击球，
那么「误报」的评估口径就得改（不能拿不完整的标注当标准答案）。

如果它们落在回合外 → 是真的干扰（观众声/喊叫/杂音）。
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
TP = z['t']; LEVEL = z['level']; DUR = z['dur']; is_far = z['is_far']; distA = z['distA']

print('回合（前170s）: %d 个' % len(M))
tot = sum(r[1] - r[0] for r in M)
print('回合总时长 %.1f 秒（占 170s 的 %.0f%%）' % (tot, 100 * tot / 170))

in_rally = np.zeros(len(TP), bool)
for t in TP:
    for a, b in M:
        if a - 0.15 <= t <= b + 0.15:
            in_rally[np.flatnonzero(TP == t)[0]] = True
            break

body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True

far = is_far & ~body
print()
print('=== 562 个候选的分布 ===')
print('  击球本体           %3d' % int(body.sum()))
print('  紧邻击球(回声)     %3d' % int(((~body) & (~is_far)).sum()))
print('  远处候选           %3d' % int(far.sum()))

print()
print('=== 远处候选：落在回合内 vs 回合外 ===')
fi = far & in_rally
fo = far & (~in_rally)
print('  落在回合内   %3d 个  (%.0f%%)' % (int(fi.sum()), 100 * fi.sum() / max(1, far.sum())))
print('  落在回合外   %3d 个' % int(fo.sum()))

print()
print('=== 落在回合内的远处候选 —— 特征像不像击球？ ===')
for name, m in (('击球本体', body), ('回合内远处候选', fi), ('回合外远处候选', fo)):
    if m.sum() == 0:
        continue
    print('  %-14s n=%3d  峰值中位 %.3f  dur中位 %5.1fms  decay中位 %5.1fms'
          % (name, int(m.sum()), np.median(LEVEL[m]), np.median(DUR[m]),
             np.median(z['decay'][m])))

print()
print('=== 回合内远处候选 的时间点分布（是否集中在某些回合）===')
for a, b in M:
    m = fi & (TP >= a - 0.15) & (TP <= b + 0.15)
    if m.sum():
        print('  回合 %6.2f-%6.2f  远处候选 %2d 个  时刻 %s'
              % (a, b, int(m.sum()), np.round(TP[m][:12], 2).tolist()))

print()
print('=== 每个回合内：所有击球 vs 候选数 ===')
for a, b in M:
    nh = int(((H >= a) & (H <= b)).sum())
    nc = int(((TP >= a) & (TP <= b)).sum())
    print('  回合 %6.2f-%6.2f  人标击球 %2d  候选 %3d' % (a, b, nh, nc))

np.savez('sig/rallymap.npz', in_rally=in_rally, body=body, far=far)
