# -*- coding: utf-8 -*-
"""事件级打分模型：把音频(自适应强度/第2小/高频绝对/最大) + 运动(近场/全场)
合成一个逻辑回归分数，留一交叉验证，扫阈值出 (检测率, 假阳数) 曲线。"""
import sys
import threading
import types

import numpy as np

import rally_stream
import eval_hits
from audio_front import auc

stub = types.ModuleType('app_server')
stub.STATE_LOCK = threading.RLock()
stub.get_state = lambda p: {'auto': [], 'auto_hits': [], 'detectedUntil': 0}
stub.save_state = lambda: None
sys.modules['app_server'] = stub

D = np.load('sig/run_v9.npz', allow_pickle=True)
mt, mn, ma = D['mt'], D['mn'], D['ma']
rises = D['rises']          # (t, rise2l, rhf, rmax) —— 缺 rise2s，从频谱补
H, R, _, _ = eval_hits.load()

# ---- 补第 2 小通道：从缓存频谱重算 ----
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
from audio_front import band_levels, rises_of, FP, SR, WIN, HOP
spec = np.load(os.path.join(ROOT, 'sig', 'vp5_spec.npy'))
lv, f, pw = band_levels(spec)
rb = rises_of(lv)
r2s_all = np.sort(rb, axis=1)[:, 1]
t_all = (np.arange(len(r2s_all)) * HOP + WIN / 2) / SR

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
job.stopped = True
with job._m_lock:
    job._mt, job._mn, job._ma = mt, mn, ma
with job._a_lock:
    job.rises_by_pass = {0: [tuple(r) for r in rises], 1: []}
job.vpass = 0
job.pass_start = 0.0

hits_all = job._hits(600.63)
cand = []
for t, s in hits_all:
    npk, apk = job._mpeak(t)
    j = int(np.searchsorted(t_all, t))
    j = min(max(j, 0), len(r2s_all) - 1)
    # 取 ±2 帧内第 2 小的最大值（对齐起音）
    r2s = float(r2s_all[max(0, j - 2):j + 3].max())
    cand.append((t, s, npk, apk, r2s))
cand = np.array(cand)
lo, hi = H[0] - 1.0, H[-1] + 1.0
inR = (cand[:, 0] >= lo) & (cand[:, 0] <= hi)
C = cand[inR]
et = C[:, 0]
y = np.zeros(len(C), bool)
for m in H:
    d = np.abs(et - (m - 0.25))
    j = int(np.argmin(d))
    if d[j] < 0.40:
        y[j] = True
print('区间内事件 %d：真 %d 假 %d' % (len(C), y.sum(), (~y).sum()))

# ---- 特征（对数压缩能量类，比值类原样）----
strength, npk, apk, r2s = C[:, 1], C[:, 2], C[:, 3], C[:, 4]
rhf = np.array([rises[min(len(rises) - 1, int(np.searchsorted(rises[:, 0], t)))] [2] for t in et])
F = np.column_stack([
    np.log(np.maximum(strength, 1e-3)),
    np.log(np.maximum(r2s, 1e-3)),
    np.log(np.maximum(rhf, 1e-3)),
    npk, apk,
    npk / (np.maximum(rhf, 0.5)),      # 运动相对声音：邻场击球声大运动小
])
names = ['log_str', 'log_r2s', 'log_rhf', 'near', 'all', 'near/rhf']
for i, nm in enumerate(names):
    print('  AUC %-9s %.3f' % (nm, auc(F[y, i], F[~y, i])))


def logistic_fit(X, yy, l2=1.0, iters=600, lr=0.3):
    nn, dd = X.shape
    w = np.zeros(dd); b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = p - yy
        w -= lr * (X.T @ g / nn + l2 * w / nn)
        b -= lr * g.mean()
    return w, b


Z = (F - F.mean(0)) / (F.std(0) + 1e-9)
# 留一
p = np.zeros(len(y))
for i in range(len(y)):
    m = np.ones(len(y), bool); m[i] = False
    if y[m].min() == y[m].max():
        p[i] = 0.5; continue
    w, b = logistic_fit(Z[m], y[m].astype(float), iters=300)
    p[i] = 1 / (1 + np.exp(-np.clip(Z[i] @ w + b, -30, 30)))
print('\n留一 AUC = %.3f' % auc(p[y], p[~y]))
print('%6s %5s %6s %8s' % ('阈值', '真留', '假过', '精确'))
for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    tp = int((p >= th)[y].sum())
    fp = int((p >= th)[~y].sum())
    print('%6.2f %5d %6d %7.1f%%' % (th, tp, fp, 100 * tp / max(1, tp + fp)))

# 全量拟合，存模型
w, b = logistic_fit(Z, y.astype(float), iters=900)
order = np.argsort(-np.abs(w))
print('\n权重：' + '  '.join('%s %+.2f' % (names[j], w[j]) for j in order))
json.dump(dict(names=names, mu=F.mean(0).tolist(), sd=F.std(0).tolist(),
               w=w.tolist(), b=float(b), loo_auc=float(auc(p[y], p[~y])),
               n_pos=int(y.sum()), n_neg=int((~y).sum())),
          open(os.path.join(ROOT, 'sig', 'hit_score_model.json'), 'w'),
          ensure_ascii=False, indent=1)
print('已保存 sig/hit_score_model.json')
