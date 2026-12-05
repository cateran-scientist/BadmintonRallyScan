# -*- coding: utf-8 -*-
"""真口径音频重标定：修齐 rises_of 后先验证离线==流水线，再扫 AF_HF/AF_K/地板。"""
import json
import os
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


thr_o = np.maximum(7.0, 3.1 * local_p90(r2s))


def gen(adm, scr, merge=0.21):
    ks = np.flatnonzero(adm)
    out, last = [], -9.0
    for kk in ks:
        t = t_all[kk]
        if out and t - last < merge:
            if scr[kk] > out[-1][1]:
                out[-1] = (t, float(scr[kk]), int(kk))
        else:
            out.append((t, float(scr[kk]), int(kk)))
            last = t
    return out


# ---- 验证：离线候选 == 流水线候选（当前常量 AF_K=1.4, AF_HF=6）----
thr_n = np.maximum(3.0, 1.4 * local_p90(r2l))
st_o, st_n = r2s / thr_o, r2l / thr_n
admit = (st_o >= 1.0) | ((st_n >= 1.0) & (rhf >= 6.0))
score = np.where(st_n >= 1.0, st_n, st_o)
evs = gen(admit, score)
offline = [(round(t, 6), round(s, 6)) for t, s, _ in evs]

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
job.stopped = True
with job._m_lock:
    job._mt, job._mn, job._ma = np.load('sig/run_v9.npz')['mt'], np.load('sig/run_v9.npz')['mn'], np.load('sig/run_v9.npz')['ma']
rmax = np.sort(rb, axis=1)[:, 3]
with job._a_lock:
    job.rises_by_pass = {0: [(t_all[i], r2s[i], r2l[i], rhf[i], rmax[i]) for i in range(n)], 1: []}
job.vpass = 0
job.pass_start = 0.0
live = [(round(t, 6), round(s, 6)) for t, s in job._hits(600.63)]
same = len(offline) == len(live) and all(abs(a[0] - b[0]) < 1e-4 and abs(a[1] - b[1]) < 1e-3
                                         for a, b in zip(offline, live))
print('离线候选 %d，流水线候选 %d，一致 %s' % (len(offline), len(live), same))
if not same:
    for i, (a, b) in enumerate(zip(offline, live)):
        if abs(a[0] - b[0]) > 1e-4 or abs(a[1] - b[1]) > 1e-3:
            print('首个不一致 @%d: offline %s vs live %s' % (i, a, b))
            break

# ---- 音频参数扫描（真口径）----
print('\n== AF_HF × AF_K × floor2 扫描 ==')
et_cov = []
for hfv in (4.0, 5.0, 6.0, 7.0, 8.0):
    for K in (1.2, 1.4, 1.6):
        for F2 in (3.0, 5.0):
            th_n = np.maximum(F2, K * local_p90(r2l))
            sn = r2l / th_n
            adm = (st_o >= 1.0) | ((sn >= 1.0) & (rhf >= hfv))
            ev = gen(adm, np.where(sn >= 1.0, sn, st_o))
            et = np.array([e[0] for e in ev])
            c55 = sum(1 for m in H if np.any((et >= m - 0.55) & (et <= m + 0.05)))
            c65 = sum(1 for m in H if np.any((et >= m - 0.65) & (et <= m + 0.15)))
            print('  HF>=%.0f K=%.1f F2=%.0f: 候选 %4d  覆盖 %d/91  宽窗 %d/91'
                  % (hfv, K, F2, len(ev), c55, c65))
