"""用已匹配上的事件量时间差（不再盲目找峰值）。"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
H, A = H[H < CLEAN_END], A[A < CLEAN_END]

z = np.load('sig/newlib2.npz', allow_pickle=True)
T, lab = z['t'], z['label']

print('=== AUD 事件 与 最近可闻击球标注 的时间差 ===')
diffs = []
for i in np.flatnonzero(lab == 'AUD'):
    if len(A) == 0:
        continue
    j = int(np.argmin(np.abs(A - T[i])))
    diffs.append(float(A[j] - T[i]))
diffs = np.array(diffs)
print('  样本 %d  中位 %+.3f s  标准差 %.3f s' % (len(diffs), np.median(diffs), diffs.std()))
print('  |差| 中位 %.3f  p90 %.3f  最大 %.3f'
      % (np.median(np.abs(diffs)), np.percentile(np.abs(diffs), 90), np.abs(diffs).max()))
print('  |差| < 0.05s: %d   < 0.10s: %d   < 0.15s: %d   < 0.20s: %d'
      % (int((np.abs(diffs) < .05).sum()), int((np.abs(diffs) < .10).sum()),
         int((np.abs(diffs) < .15).sum()), int((np.abs(diffs) < .20).sum())))

print()
print('=== 若把容差放宽，检测率会怎样？（基于当前事件库）===')
print('  容差   命中可闻击球   命中率')
for tol in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
    n = 0
    for a in A:
        if len(T) == 0:
            break
        if np.min(np.abs(T - a)) <= tol:
            n += 1
    print('  ±%.2fs  %2d/%d  %.0f%%' % (tol, n, len(A), 100 * n / len(A)))

print()
print('=== 所有击球(含轻的) 同样口径 ===')
for tol in (0.20, 0.30, 0.40):
    n = sum(1 for a in H if len(T) and np.min(np.abs(T - a)) <= tol)
    print('  ±%.2fs  %2d/%d  %.0f%%' % (tol, n, len(H), 100 * n / len(H)))

print()
print('=== 「所有击球」里两套都没检出的拍（真正的音频盲区）===')
blind = [h for h in H if (len(T) == 0 or np.min(np.abs(T - h)) > 0.30)]
print('  %d 个: %s' % (len(blind), np.round(blind, 2).tolist()))
for h in blind:
    i0 = max(0, int((h - 0.5) * 1000)); i1 = min(len(T), int((h + 0.5) * 1000))
    near = [(round(float(T[i]), 2), lab[i]) for i in range(i0, i1)]
    print('    %.2f 附近事件: %s' % (h, near if near else '（完全空白）'))
