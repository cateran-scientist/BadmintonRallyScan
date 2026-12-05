# -*- coding: utf-8 -*-
"""段级参数扫描：MERGE_GAP / VALLEY_* / 断链间隔（hazard 随检测率收紧）。"""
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
print('联合候选 %d' % len(cand))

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

rows = []
for gap in (2.9, 3.4, 4.3):
    job.gap = gap
    for mg in (0.4, 0.7, 1.0):
        rally_stream.MERGE_GAP = mg
        for vh in (1, 2, 3):
            rally_stream.VALLEY_HITS = vh
            for vl in (0.015, 0.020):
                rally_stream.VALLEY_LOW = vl
                segs = job._segment(cand, 600.63, final=True)
                A = np.array([t for t, _ in job._valid])
                G = [(g['start'], g['end']) for g in segs]
                rec35 = float(np.mean([np.min(np.abs(A - h)) <= 0.35 for h in H])) if len(A) else 0.0
                h, m2, ms, f2 = eval_hits.eval_rally(R, G)
                f1 = 2 * h / max(1, 2 * h + m2 + ms + f2)
                rows.append((gap, mg, vh, vl, len(A), rec35, h, m2, ms, f2, f1, len(G)))

rows.sort(key=lambda x: -x[10])
print('== 段级扫描 top15 ==')
print('%5s %5s %4s %6s | %5s %7s | %12s | %5s %4s' %
      ('gap', 'mrg', 'vhit', 'vlow', '拍数', '检测率.35', '回 h/m/ms/f', 'F1', '段'))
for r in rows[:15]:
    print('%5.1f %5.1f %4d %6.3f | %5d %6.1f%% | %2d/%d/%d/%d  | %.3f %4d'
          % (r[0], r[1], r[2], r[3], r[4], 100 * r[5], r[6], r[7], r[8], r[9], r[10], r[11]))
