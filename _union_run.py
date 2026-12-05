# -*- coding: utf-8 -*-
"""联合候选：旧判据（第2小, 7dB, 3.1×p90 —— 精度骨架）
∪ 新自适应通道 AND 绝对高频地板（补软拍/远半场拍）。
离线复用 npz 运动数组 + spec 频谱，跑 shim 流水线 + 门控扫描。"""
import json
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
rmx = rb.max(axis=1)

edges = np.arange(0, n, 200)


def local_p90(v):
    loc = np.array([np.percentile(v[max(e - 180, 0):e + 200], 90) for e in edges])
    return np.interp(np.arange(n), edges, loc)


thr_old = np.maximum(7.0, 3.1 * local_p90(r2s))
thr_new = np.maximum(3.0, 1.4 * local_p90(r2l))

HF_FLOOR = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
K_NEW = float(sys.argv[2]) if len(sys.argv) > 2 else 1.4

admit_old = (r2s / thr_old) >= 1.0
admit_new = (r2l / thr_new) >= 1.0
admit_new &= rhf >= HF_FLOOR
admit = admit_old | admit_new
# 打分统一用新强度（无则用旧）
score = np.where(admit_new, r2l / thr_new, r2s / thr_old)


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


evs = gen(admit, score)
et = np.array([e[0] for e in evs])
cov55 = sum(1 for m in H if np.any((et >= m - 0.55) & (et <= m + 0.05)))
cov65 = sum(1 for m in H if np.any((et >= m - 0.65) & (et <= m + 0.15)))
print('联合候选 %d（%.0f/min）：声音窗覆盖 %d/91，宽窗 %d/91  [HF>=%dB, K=%.1f]'
      % (len(evs), len(evs) / 10.01, cov55, cov65, HF_FLOOR, K_NEW))

# 候选带运动峰值
job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
job.stopped = True
with job._m_lock:
    job._mt, job._mn, job._ma = mt, mn, ma
with job._a_lock:
    job.rises_by_pass = {0: [tuple(r) for r in rb], 1: []}
job.vpass = 0
job.pass_start = 0.0

# shim _hits：直接用离线候选
job._hits = lambda until: [(t, s) for t, s, _ in evs if t <= until]

hit_gap.T_DOUBLE = 0.30       # 声音时间轴：p10 相邻真拍 0.49s，0.45 会吃真拍

rows = []
for st in (1.0, 1.1, 1.2, 1.4, 1.6, 2.0):
    for npp in (0.020, 0.030, 0.040):
        for app, nmin in ((0.060, 0.018), (0.080, 0.012), (0.100, 0.008)):
            rally_stream.STRENGTH = st
            rally_stream.NEAR_PEAK = npp
            rally_stream.ALL_PEAK = app
            rally_stream.NEAR_MIN = nmin
            segs = job._segment([(t, s) for t, s, _ in evs], 600.63, final=True)
            A = np.array([t for t, _ in job._valid])
            G = [(g['start'], g['end']) for g in segs]
            rec35 = float(np.mean([np.min(np.abs(A - h)) <= 0.35 for h in H])) if len(A) else 0.0
            _, prec, nin, _ = eval_hits.pr(H, A, R, 0.35)
            h, m2, ms, f2 = eval_hits.eval_rally(R, G)
            f1 = 2 * h / max(1, 2 * h + m2 + ms + f2)
            rows.append((st, npp, app, nmin, len(A), rec35, prec, h, m2, ms, f2, f1))

rows.sort(key=lambda x: -x[11])
print('\n== 联合候选 + 门控扫描（DOUBLE_SPAN=0.30）==')
print('%5s %6s %6s %6s | %5s %7s %7s | %12s | %5s' %
      ('STR', 'NEAR', 'ALL', 'NMIN', '拍数', '检测率.35', '精确.35', '回 h/m/ms/f', 'F1'))
for r in rows[:14]:
    print('%5.2f %6.3f %6.3f %6.3f | %5d %6.1f%% %6.1f%% | %2d/%d/%d/%d  | %.3f'
          % (r[0], r[1], r[2], r[3], r[4], 100 * r[5], 100 * r[6], r[7], r[8], r[9], r[10], r[11]))
