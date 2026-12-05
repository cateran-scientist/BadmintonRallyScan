"""修正事件库：把「击球本体」和「回声/余音」分开。

问题：一次击球在音频上会产生「本体 + 回声 + 球落地」，起音检测把它们都切成事件，
用「±0.30s 内最近的人标」贴标签会让回声也变成正样本，稀释训练信号。

修正：每个可闻击球附近，dmax（最大抬升）最大的那个事件 = 本体（正样本），
其余 = ECHO（回声，不算击球）。
"""
import json
import numpy as np
from collections import Counter

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
L = np.array(sorted(float(x) for x in d.get('landings') or []))
H = H[H < CLEAN_END]
A = A[A < CLEAN_END]
L = L[L < CLEAN_END]

z = np.load('sig/newlib.npz', allow_pickle=True)
T = z['t']
lab = z['label']
dmax = z['dmax']

newlab = lab.copy()

# ---- 1) 每个可闻击球：最强的那个事件=本体，其余=ECHO ----
BODY_TOL = 0.30
for a in A:
    idx = np.flatnonzero(np.abs(T - a) <= BODY_TOL)
    if len(idx) == 0:
        continue
    # 排除已被判为 LAND 的（球落地声不是击球）
    idx = np.array([i for i in idx if lab[i] != 'LAND'])
    if len(idx) == 0:
        continue
    best = idx[np.argmax(dmax[idx])]
    for i in idx:
        if i != best:
            newlab[i] = 'ECHO'

# ---- 2) 每个「所有击球」但不在可闻集合里的：太轻 ----
# LIGHT 已经标好了，但其中可能也混了回声 → 同样取最强为本体
for h in H:
    if np.min(np.abs(A - h)) > 0.5:          # 太轻听不见的那 5 拍
        idx = np.flatnonzero(np.abs(T - h) <= BODY_TOL)
        if len(idx) == 0:
            continue
        best = idx[np.argmax(dmax[idx])]
        for i in idx:
            if i != best:
                newlab[i] = 'ECHO'

# ---- 3) 球落：同样可能多检 → 最强为本体 ----
for l in L:
    idx = np.flatnonzero(np.abs(T - l) <= BODY_TOL)
    if len(idx) == 0:
        continue
    best = idx[np.argmax(dmax[idx])]
    for i in idx:
        if newlab[i] == 'LAND' and i != best:
            newlab[i] = 'ECHO'

out = {k: z[k] for k in z.files}
out['label'] = newlab
np.savez('sig/newlib2.npz', **out)

print('修正后事件库（%d 个事件）:' % len(T))
for k, v in Counter(newlab.tolist()).most_common():
    print('  %-6s %d' % (k, v))

# ---- 检查：每个可闻击球是否都找到了本体 ----
miss = 0
for a in A:
    idx = np.flatnonzero(np.abs(T - a) <= BODY_TOL)
    if not any(newlab[i] == 'AUD' for i in idx):
        miss += 1
        print('  ! 可闻击球 %.2f 附近没有本体事件' % a)
print('\n可闻击球 %d 个，其中 %d 个附近找不到声音事件' % (len(A), miss))

# ---- 光事件（太轻的 5 拍）----
print('\n太轻击球附近的事件:')
for h in H:
    if np.min(np.abs(A - h)) > 0.5:
        idx = np.flatnonzero(np.abs(T - h) <= BODY_TOL)
        s = ', '.join('%s(dmax=%.0f)' % (newlab[i], dmax[i]) for i in idx)
        print('  %.2f: %s' % (h, s if s else '（无事件）'))
