# -*- coding: utf-8 -*-
"""候选级可分性：强度 × 近场运动 × 全场运动 的交叉表。
真 = 声音窗 [m-0.65, m+0.15] 内离标记最近且 <0.35s 的候选。"""
import sys
import threading
import types

import numpy as np

import rally_stream
import eval_hits

stub = types.ModuleType('app_server')
stub.STATE_LOCK = threading.RLock()
stub.get_state = lambda p: {'auto': [], 'auto_hits': [], 'detectedUntil': 0}
stub.save_state = lambda: None
sys.modules['app_server'] = stub

D = np.load('sig/run_v9.npz', allow_pickle=True)
mt, mn, ma = D['mt'], D['mn'], D['ma']
rises = D['rises']
H, R, _, _ = eval_hits.load()

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
job.stopped = True
with job._m_lock:
    job._mt, job._mn, job._ma = mt, mn, ma
with job._a_lock:
    job.rises_by_pass = {0: [tuple(r) for r in rises], 1: []}
job.vpass = 0
job.pass_start = 0.0

hits_all = job._hits(600.63)
cand = np.array([(t, s, *job._mpeak(t)) for t, s in hits_all])
# 标记区间（多留 1s）
lo, hi = H[0] - 1.0, H[-1] + 1.0
inR = (cand[:, 0] >= lo) & (cand[:, 0] <= hi)
cand_in = cand[inR]
et = cand_in[:, 0]
is_true = np.zeros(len(cand_in), bool)
for m in H:
    d = np.abs(et - (m - 0.25))
    j = int(np.argmin(d))
    if d[j] < 0.40:
        is_true[j] = True
print('区间内候选 %d：真 %d 假 %d' % (len(cand_in), is_true.sum(), (~is_true).sum()))

st, npk, apk = cand_in[:, 1], cand_in[:, 2], cand_in[:, 3]
from audio_front import auc
print('AUC: strength %.3f  near %.3f  all %.3f' % (auc(st[is_true], st[~is_true]),
                                                   auc(npk[is_true], npk[~is_true]),
                                                   auc(apk[is_true], apk[~is_true])))

print('\n交叉表：行=strength 档，列=near 档；格子里 真数/假数（真占比）')
st_bins = [1.0, 1.3, 1.6, 2.0, 2.6, 3.5, 99]
np_bins = [0.0, 0.010, 0.020, 0.030, 0.045, 9]
print('%12s' % 'str\\near' + ''.join('%14s' % ('%.3f-%.3f' % (a, b)) for a, b in
                                     zip(np_bins[:-1], np_bins[1:])))
for a, b in zip(st_bins[:-1], st_bins[1:]):
    rs = (st >= a) & (st < b)
    row = '%4.1f-%5.1f    ' % (a, b) if b < 99 else '%4.1f+        ' % a
    for c, d in zip(np_bins[:-1], np_bins[1:]):
        cell = rs & (npk >= c) & (npk < d)
        n_t, n_f = int((cell & is_true).sum()), int((cell & ~is_true).sum())
        pct = ('%3.0f%%' % (100 * n_t / (n_t + n_f))) if (n_t + n_f) else '  -'
        row += '%8d/%-4d%s' % (n_t, n_f, pct)
    print(row)

# 现有门（near>=0.030 or (all>=0.060 & near>=0.018)）在真/假上的通过率
gate = (npk >= 0.030) | ((apk >= 0.060) & (npk >= 0.018))
print('\n现有运动门：真通过 %.0f%% (%d/%d)，假通过 %.0f%% (%d/%d)'
      % (100 * gate[is_true].mean(), gate[is_true].sum(), is_true.sum(),
         100 * gate[~is_true].mean(), gate[~is_true].sum(), (~is_true).sum()))

# 候选规则搜索：strength 下限 × near 下限 × (all 下限 & near 极低通道)
print('\n规则网格：通过 = strength>=S 且 (near>=N 或 (all>=A 且 near>=N2))')
rows = []
for S in (1.0, 1.3, 1.6, 2.0, 2.5, 3.0):
    for N in (0.030, 0.022, 0.015, 0.010, 0.006):
        for A_ in (0.060, 0.080, 0.100):
            for N2 in (0.004,):
                g = (st >= S) & ((npk >= N) | ((apk >= A_) & (npk >= N2)))
                tp = int((g & is_true).sum())
                fp = int((g & ~is_true).sum())
                f1 = 2 * tp / max(1, 2 * tp + fp + (is_true.sum() - tp))
                rows.append((f1, tp, fp, S, N, A_, N2))
rows.sort(reverse=True)
print('%5s %5s %6s %6s %7s %7s %7s' % ('F1', '真', '假', 'S', 'N', 'A', 'N2'))
for f1, tp, fp, S, N, A_, N2 in rows[:12]:
    print('%.3f %5d %6d %6.1f %7.3f %7.3f %7.3f' % (f1, tp, fp, S, N, A_, N2))
print('（真共 %d；全通过 = %d 真 / %d 假）' % (is_true.sum(), is_true.sum(), (~is_true).sum()))

# 双击抑制误伤检查：真候选是否被更强邻居顶掉
kept_by_gate = g  # 最优规则下再看
print('\n双击抑制检查（0.45s 内留强者）：真候选被更强的假候选顶掉的个数')
cands_sorted = cand_in[np.argsort(cand_in[:, 0])]
sup = 0
for i in range(len(cands_sorted) - 1):
    if cands_sorted[i + 1, 0] - cands_sorted[i, 0] < 0.45:
        # 留强的；若被顶掉的是真，留下的是假 → 误伤
        a_true, b_true = is_true[i], is_true[i + 1]
        if cands_sorted[i, 1] >= cands_sorted[i + 1, 1]:
            if a_true and not b_true:
                pass
            elif b_true and not a_true:
                sup += 1
print('  真被假顶掉 %d 对' % sup)
