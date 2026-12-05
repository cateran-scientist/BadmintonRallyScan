# -*- coding: utf-8 -*-
"""段级诊断：最优配置下 44 段，真（覆盖人工回合）vs 假，在段级特征上是否可分。"""
import os
import sys
import threading
import types

import numpy as np

import rally_stream
import eval_hits
import hit_gap

stub = types.ModuleType('app_server')
stub.STATE_LOCK = threading.RLock()
stub.get_state = lambda p: {'auto': [], 'auto_hits': [], 'detectedUntil': 0}
stub.save_state = lambda: None
sys.modules['app_server'] = stub

D = np.load('sig/run_v9.npz', allow_pickle=True)
mt, mn, ma = D['mt'], D['mn'], D['ma']
H, R, _, _ = eval_hits.load()

ROOT = os.path.dirname(os.path.abspath(__file__))
from audio_front import band_levels, rises_of, SR, WIN, HOP
spec = np.load(os.path.join(ROOT, 'sig', 'vp5_spec.npy'))
lv, f, pw = band_levels(spec)
rb = rises_of(lv)
n = len(rb)
t_all = (np.arange(n) * HOP + WIN / 2) / SR
r2s = np.sort(rb, axis=1)[:, 1]
r2l = np.sort(rb, axis=1)[:, 2]
rhf = rb[:, 3]
edges = np.arange(0, n, 200)


def local_p90(v):
    loc = np.array([np.percentile(v[max(e - 180, 0):e + 200], 90) for e in edges])
    return np.interp(np.arange(n), edges, loc)


thr_old = np.maximum(7.0, 3.1 * local_p90(r2s))
thr_new = np.maximum(3.0, 1.4 * local_p90(r2l))
admit = ((r2s / thr_old) >= 1.0) | (((r2l / thr_new) >= 1.0) & (rhf >= 6.0))
score = np.where((r2l / thr_new) >= 1.0, r2l / thr_new, r2s / thr_old)
ks = np.flatnonzero(admit)
evs, last = [], -9.0
for kk in ks:
    t = t_all[kk]
    if evs and t - last < 0.21:
        if score[kk] > evs[-1][1]:
            evs[-1] = (t, float(score[kk]), int(kk))
    else:
        evs.append((t, float(score[kk]), int(kk)))
        last = t
cand = [(t, s) for t, s, _ in evs]

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
job.stopped = True
with job._m_lock:
    job._mt, job._mn, job._ma = mt, mn, ma
with job._a_lock:
    job.rises_by_pass = {0: [tuple(r) for r in rb], 1: []}
job.vpass = 0
job.pass_start = 0.0
job._hits = lambda until: [(t, s) for t, s in cand if t <= until]
hit_gap.T_DOUBLE = 0.30

rally_stream.STRENGTH = 1.6
rally_stream.NEAR_PEAK = 0.020
rally_stream.ALL_PEAK = 0.060
rally_stream.NEAR_MIN = 0.018
rally_stream.MERGE_GAP = 0.4
rally_stream.VALLEY_LOW = 0.015
rally_stream.VALLEY_HITS = 1
job.gap = 2.9

segs = job._segment(cand, 600.63, final=True)
A = np.array([t for t, _ in job._valid])
h, m2, ms, f2 = eval_hits.eval_rally(R, [(g['start'], g['end']) for g in segs])
print('段 %d  击球 %d  回合 %d/%d/%d/%d' % (len(segs), len(A), h, m2, ms, f2))

print('\n%8s %8s %6s %4s %8s %8s %8s %6s' %
      ('start', 'end', '时长', '拍', 'near均', 'all均', 'near峰', '真假'))
rows = []
for g in segs:
    a, b = g['start'], g['end']
    i0 = int(np.searchsorted(mt, a)); i1 = int(np.searchsorted(mt, b))
    mn_, ma_ = mn[i0:i1], ma[i0:i1]
    cov = max([eval_hits.overlap(r[0], r[1], a, b) for r in R] or [0])
    lab = '真' if cov >= 0.45 else '假'
    rows.append((a, b, b - a, g['hits'], float(mn_.mean()) if len(mn_) else 0,
                 float(ma_.mean()) if len(ma_) else 0, float(mn_.max()) if len(mn_) else 0, lab))
    print('%8.2f %8.2f %6.1f %4d %8.4f %8.4f %8.4f %6s'
          % (a, b, b - a, g['hits'], rows[-1][4], rows[-1][5], rows[-1][6], lab))

T = np.array([r for r in rows if r[7] == '真'], object)
F = np.array([r for r in rows if r[7] == '假'], object)
print('\n真 %d 段 vs 假 %d 段（中位数）' % (len(T), len(F)))
for i, nm in enumerate(['时长', '拍数', 'near均', 'all均', 'near峰']):
    tv_ = np.median([r[i + 2] for r in T]); fv_ = np.median([r[i + 2] for r in F])
    print('  %-6s 真 %.3f  假 %.3f' % (nm, tv_, fv_))

# 规则搜索：段级拒真最少、假杀最多
print('\n段级规则网格（淘汰条件）:')
best = []
for dmin in (0.0, 1.5, 2.5, 3.5):
    for hmin in (0, 2, 3, 4):
        for mmin in (0.0, 0.008, 0.012, 0.016):
            kill_t = sum(1 for r in T if r[2] < dmin or r[3] < hmin or r[4] < mmin)
            kill_f = sum(1 for r in F if r[2] < dmin or r[3] < hmin or r[4] < mmin)
            best.append((kill_f - 3 * kill_t, kill_t, kill_f, dmin, hmin, mmin))
best.sort(reverse=True)
for sc, kt, kf, dmin, hmin, mmin in best[:10]:
    print('  时长<%.1f 或 拍<%d 或 near均<%.3f → 杀真 %d 杀假 %d'
          % (dmin, hmin, mmin, kt, kf))
