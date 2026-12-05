# -*- coding: utf-8 -*-
"""最终工作点选择：3 个音频配置 × 门控 × 段参数，输出帕累托前沿（打印列已修正）。"""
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
st_o = r2s / thr_o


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


mt = np.load('sig/run_v9.npz')['mt']
mn = np.load('sig/run_v9.npz')['mn']
ma = np.load('sig/run_v9.npz')['ma']
rmax = np.sort(rb, axis=1)[:, 3]

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
job.stopped = True
with job._m_lock:
    job._mt, job._mn, job._ma = mt, mn, ma
with job._a_lock:
    pass
job.vpass = 0
job.pass_start = 0.0

AUDIO_CFGS = [('HF4_K1.2', 4.0, 1.2, 3.0), ('HF4_K1.4', 4.0, 1.4, 3.0), ('HF6_K1.4', 6.0, 1.4, 3.0)]
rows = []
for name, hfv, K, F2 in AUDIO_CFGS:
    thr_n = np.maximum(F2, K * local_p90(r2l))
    st_n = r2l / thr_n
    admit = (st_o >= 1.0) | ((st_n >= 1.0) & (rhf >= hfv))
    score = np.where(st_n >= 1.0, st_n, st_o)
    evs = gen(admit, score)
    cand = [(t, s) for t, s, _ in evs]
    with job._a_lock:
        job.rises_by_pass = {0: [(t_all[i], r2s[i], r2l[i], rhf[i], rmax[i]) for i in range(n)], 1: []}
    job._hits = lambda until, _c=cand: [(t, s) for t, s in _c if t <= until]
    for st in (1.0, 1.2, 1.4, 1.6):
        for npp in (0.015, 0.020, 0.030):
            rally_stream.STRENGTH = st
            rally_stream.NEAR_PEAK = npp
            rally_stream.ALL_PEAK = 0.060
            rally_stream.NEAR_MIN = 0.018
            for gap in (2.4, 2.9, 3.4):
                job.gap = gap
                rally_stream.MERGE_GAP = 0.4
                rally_stream.VALLEY_LOW = 0.020
                rally_stream.VALLEY_HITS = 1
                segs = job._segment(cand, 600.63, final=True)
                A = np.array([t for t, _ in job._valid])
                G = [(g['start'], g['end']) for g in segs]
                rec35 = float(np.mean([np.min(np.abs(A - h)) <= 0.35 for h in H])) if len(A) else 0.
                rec50 = float(np.mean([np.min(np.abs(A - h)) <= 0.50 for h in H])) if len(A) else 0.
                _, prec, nin, _ = eval_hits.pr(H, A, R, 0.35)
                h_, m2, ms, f2 = eval_hits.eval_rally(R, G)
                f1 = 2 * h_ / max(1, 2 * h_ + m2 + ms + f2)
                rows.append(dict(aud=name, st=st, npp=npp, gap=gap, n=len(A), rec35=rec35,
                                 rec50=rec50, prec=prec, h=h_, m=m2, ms=ms, f=f2, f1=f1,
                                 nseg=len(G)))

rows.sort(key=lambda x: -x['rec35'])
print('== 帕累托：检测率降序（打印列已修正）==')
print('%-9s %5s %6s %4s | %5s %6s %6s %6s | %11s %4s %6s' %
      ('音频', 'STR', 'NEAR', 'gap', '拍数', '检测率.5', '精确', '回合率', '回 h/m/ms/f', '段', 'F1'))
seen = set()
for r in rows:
    key = round(r['rec35'], 3)
    if key in seen:
        continue
    seen.add(key)
    print('%-9s %5.2f %6.3f %4.1f | %5d %5.1f%% %5.1f%% %5.1f%% | %2d/%d/%d/%d  %4d %.3f'
          % (r['aud'], r['st'], r['npp'], r['gap'], r['n'], 100 * r['rec50'], 100 * r['prec'],
             100 * r['h'] / len(R), r['h'], r['m'], r['ms'], r['f'], r['nseg'], r['f1']))
print('\n== F1 降序 top10 ==')
for r in sorted(rows, key=lambda x: -x['f1'])[:10]:
    print('%-9s %5.2f %6.3f %4.1f | %5d %5.1f%% %5.1f%% %5.1f%% | %2d/%d/%d/%d  %4d %.3f'
          % (r['aud'], r['st'], r['npp'], r['gap'], r['n'], 100 * r['rec50'], 100 * r['prec'],
             100 * r['h'] / len(R), r['h'], r['m'], r['ms'], r['f'], r['nseg'], r['f1']))
json.dump([{k: (float(v) if isinstance(v, (int, float)) else v) for k, v in r.items()}
           for r in rows[:60]], open('sig/final_pareto.json', 'w'), ensure_ascii=False, indent=1)
print('\n已存 sig/final_pareto.json')
