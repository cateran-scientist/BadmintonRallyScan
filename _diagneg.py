"""诊断负样本池：1743 个候选里，哪些是真干扰，哪些是「同一击球的回声」？

关键判断：如果负样本大部分紧邻人标击球（回声/余音/落地），
那问题不在分类器，而在「一次击球会产生几个事件」——应该用规则合并，
而不是让模型去学 1700 个负样本。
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

z = np.load('sig/candfeat.npz', allow_pickle=True)
T = z['t']; mask = z['mask']; dmax = z['dmax']

# 负样本到最近可闻击球的距离
dist = np.array([np.min(np.abs(A - t)) if len(A) else 9.9 for t in T])
neg = ~mask
print('=== 负样本按「离最近人标击球的距离」分层 ===')
edges = [0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 5.0, 99]
for i in range(len(edges) - 1):
    m = neg & (dist >= edges[i]) & (dist < edges[i + 1])
    print('  %.1f-%.1fs  %4d 个 (%.0f%%)   dmax 中位 %.1f'
          % (edges[i], edges[i + 1], m.sum(), 100 * m.sum() / neg.sum(),
             np.median(dmax[m]) if m.sum() else 0))

# 严格定义：真干扰 = 离任何人标击球都 >0.8s 的候选
far = neg & (dist > 0.8)
near = neg & (dist <= 0.8)
print()
print('紧邻击球的负样本（回声/落地/余音）: %d 个' % near.sum())
print('远处的负样本（真干扰：球鞋/人声/观众）: %d 个' % far.sum())

print()
print('=== 每个击球附近有多少候选？（看回声密度）===')
cnt = []
for a in A:
    n = int((np.abs(T - a) <= 0.8).sum())
    cnt.append(n)
cnt = np.array(cnt)
print('  中位 %.0f 个  p90 %.0f 个  最多 %d 个' % (np.median(cnt), np.percentile(cnt, 90), cnt.max()))

print()
print('=== 用「每击球只留最强 + 0.8s 内抑制」规则后的候选数 ===')
keep = []
used = np.zeros(len(T), bool)
order = np.argsort(-dmax)
for i in order:
    if used[i]:
        continue
    # 若这个候选离某个击球本体很近，且它不是本体 → 抑制
    keep.append(i)
    used[np.abs(T - T[i]) <= 0.8] = True
keep = np.array(sorted(keep))
print('  抑制后候选 %d 个（原始 %d）' % (len(keep), len(T)))
print('  其中击球本体 %d 个' % mask[keep].sum())

print()
print('=== 远处干扰候选的特征（这些才是分类器要对付的）===')
for k in ('dmax', 'dmean', 'flat', 'hf', 'lf', 'centroid', 'rise_ms', 'dur_ms', 'level'):
    v = z[k]
    print('  %-10s 击球本体中位 %8.2f   远处干扰中位 %8.2f'
          % (k, np.median(v[mask]), np.median(v[far])))

print()
print('=== 球落声特征（也该被排除）===')
for k in ('dmax', 'flat', 'hf', 'lf', 'centroid', 'rise_ms'):
    v = z[k]
    dl = np.array([np.min(np.abs(T - l)) for l in L]) if len(L) else np.array([9.9])
    isl = dl <= 0.5
    print('  %-10s 球落附近中位 %8.2f' % (k, np.median(v[isl]) if isl.any() else 0))
