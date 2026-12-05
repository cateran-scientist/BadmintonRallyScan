# -*- coding: utf-8 -*-
"""用 _fq6.npz 复核评估口径：一次击球在 ±0.3s 里被算了 5 个候选，
   正样本里混进了大量回声/混响峰 → 先把候选按事件聚簇，再看可分性。
"""
import json
import numpy as np

z = np.load('sig/fq6.npz')
T = z['t']; is_hit = z['is_hit']; is_land = z['is_land']; is_neg = z['is_neg']
siz = z['siz']; sizdec = z['sizdec']
centroid = z['centroid']; loud = z['loud']; body = z['body']; brsum = z['brsum']
distA = z['distA']; distL = z['distL']

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
A = np.array(sorted(float(x) for x in (st[KEY].get('hits_audible') or [])))
A = A[A < 175.0]
L = np.array(sorted(float(x) for x in (st[KEY].get('landings') or [])))
L = L[L < 175.0]

print('候选 %d 个，其中落在人标 ±0.30s 内的 %d 个 = 每拍 %.1f 个'
      % (len(T), is_hit.sum(), is_hit.sum() / max(1, len(A))))
for a in A[:8]:
    n = ((T >= a - 0.3) & (T <= a + 0.3)).sum()
    print('   %.2fs 附近候选 %d 个' % (a, n))


def auc(a, b):
    if len(a) == 0 or len(b) == 0:
        return .5
    v = np.r_[a, b]; o = np.argsort(v, kind='mergesort')
    r = np.empty(len(v)); r[o] = np.arange(1, len(v) + 1)
    s = v[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


# ---------- 聚簇：0.45s 内只留一个（取 8~16k 抬升最强的那个） ----------
order = np.argsort(-siz)
picked = []
for i in order:
    if any(abs(T[i] - T[j]) < 0.45 for j in picked):
        continue
    picked.append(i)
picked = np.array(sorted(picked))
T2 = T[picked]
dA = np.array([np.min(np.abs(A - t)) for t in T2])
dL = np.array([np.min(np.abs(L - t)) if len(L) else 99 for t in T2])
h2 = dA <= 0.30
l2 = (~h2) & (dL <= 0.40)
n2 = (~h2) & (~l2) & (dA > 0.90)
print()
print('聚簇后事件 %d：击球 %d / 球落 %d / 噪声 %d（余下 %d 是击球边缘的回声）'
      % (len(T2), h2.sum(), l2.sum(), n2.sum(), len(T2) - h2.sum() - l2.sum() - n2.sum()))
print('事件级命中率上限 = %d/%d = %.1f%%'
      % (int((dA <= 0.30).sum()), len(A), 100 * (dA <= 0.30).sum() / len(A)))

F = {k: v[picked] for k, v in
     [('siz', siz), ('sizdec', sizdec), ('centroid', centroid),
      ('loud', loud), ('body', body), ('brsum', brsum)]}

print()
print('=== 事件级单特征 AUC（击球 vs 噪声；球落另算）===')
for k, v in F.items():
    print('  %-9s 击球%8.2f  噪声%8.2f  球落%8.2f   AUC噪声 %.3f  AUC球落 %.3f'
          % (k, np.median(v[h2]), np.median(v[n2]), np.median(v[l2]),
             auc(v[h2], v[n2]), auc(v[h2], v[l2])))

# ---------- 两特征规则，前半段定阈值、后半段考 ----------
print()
print('=== 规则：8~16k 抬升 >= S 且 咝声衰减 <= D（阈值只用前半段挑）===')
tr = T2 < 87.5
te = ~tr
best = None
for S in range(10, 46, 2):
    for D in (999, 60, 45, 35, 30, 25, 20):
        sel = (F['siz'] >= S) & (F['sizdec'] <= D)
        m = tr & sel
        if m.sum() < 3:
            continue
        det = (h2 & m).sum() / max(1, h2[tr].sum())
        rel = (h2 & m).sum() / m.sum()
        sc = det * rel
        if best is None or sc > best[0]:
            best = (sc, S, D, det, rel)
_, S, D, detr, relr = best
sel = (F['siz'] >= S) & (F['sizdec'] <= D)
m = te & sel
n_hit_te = h2[te].sum()
det = (h2 & m).sum()
print('  选中 S=%ddB D=%dms（训练段 检测率%.0f%% 可信度%.0f%%）'
      % (S, D, 100 * detr, 100 * relr))
print('  测试段：检出 %d/%d = 检测率 %.1f%% ，机标 %d 个中真 %d 个 = 可信度 %.1f%%'
      % (det, n_hit_te, 100 * det / max(1, n_hit_te), m.sum(), det, 100 * det / max(1, m.sum())))

# ---------- 只看「响亮且尖」：siz + loud 联合 ----------
print()
print('=== 对照：siz>=24 且 loud>=12（不学阈值，直接看）===')
for S, Lo in ((20, 10), (24, 10), (24, 12), (28, 12), (28, 14)):
    m = (F['siz'] >= S) & (F['loud'] >= Lo) & te
    print('  S=%d L=%d → 检出 %d/%d=%.0f%%  机标%d 可信度%.0f%%'
          % (S, Lo, (h2 & m).sum(), n_hit_te, 100 * (h2 & m).sum() / max(1, n_hit_te),
             m.sum(), 100 * (h2 & m).sum() / max(1, m.sum())))
