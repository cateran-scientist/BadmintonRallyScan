# -*- coding: utf-8 -*-
"""内存扫描（真流水线口径）：跑一次 DetectJob，之后所有门控/段参数在内存里扫，
彻底消除「离线口径 ≠ 流水线口径」的偏差。"""
import json
import sys
import threading
import time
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
LAB_END = max(b for a, b in R)

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
t0 = time.time()
job.run()
el = time.time() - t0
print('跑完 %.1fs（%.1f× 实时），错误 %s' % (el, 600 / el, job.error))

hits_all = job._hits(600.63)
print('音频候选 %d（%.0f/min）' % (len(hits_all), len(hits_all) / 10.01))

rows = []
for st in (1.0, 1.2, 1.4, 1.6, 1.8):
    for npp in (0.015, 0.020, 0.030):
        rally_stream.STRENGTH = st
        rally_stream.NEAR_PEAK = npp
        rally_stream.ALL_PEAK = 0.060
        rally_stream.NEAR_MIN = 0.018
        for gap in (2.4, 2.9, 3.4):
            job.gap = gap
            for mg in (0.4, 0.7):
                rally_stream.MERGE_GAP = mg
                for vl in (0.015, 0.020):
                    rally_stream.VALLEY_LOW = vl
                    rally_stream.VALLEY_HITS = 1
                    segs = job._segment(hits_all, 600.63, final=True)
                    A = np.array([t for t, _ in job._valid])
                    G = [(g['start'], g['end']) for g in segs]
                    rec35 = float(np.mean([np.min(np.abs(A - h)) <= 0.35 for h in H])) if len(A) else 0.
                    rec50 = float(np.mean([np.min(np.abs(A - h)) <= 0.50 for h in H])) if len(A) else 0.
                    _, prec, nin, _ = eval_hits.pr(H, A, R, 0.35)
                    h_, m2, ms, f2 = eval_hits.eval_rally(R, G)
                    f1 = 2 * h_ / max(1, 2 * h_ + m2 + ms + f2)
                    rows.append((rec35, st, npp, gap, mg, vl, len(A), rec50, prec,
                                 h_, m2, ms, f2, f1, len(G)))

rows.sort(key=lambda x: -x[0])
print('== 按击球检测率排序 top18 ==')
print('%6s %5s %6s %4s %4s %5s | %5s %6s %6s %6s | %11s | %4s %4s' %
      ('检测率.35', 'STR', 'NEAR', 'gap', 'mrg', 'vlow', '拍数', '检测率.5', '精确', '回合率', '回 h/m/ms/f', '误', 'F1'))
for r in rows[:18]:
    print('%5.1f%% %5.2f %6.3f %4.1f %4.1f %5.3f | %5d %5.1f%% %5.1f%% %5.1f%% | %2d/%d/%d/%d  | %4d %.3f'
          % (100 * r[0], r[1], r[2], r[3], r[4], r[5], r[6], 100 * r[7], 100 * r[8],
             100 * r[9] / len(R), r[9], r[10], r[11], r[12], r[13], r[14]))
print('== 按 F1 排序 top10 ==')
for r in sorted(rows, key=lambda x: -x[13])[:10]:
    print('%5.1f%% %5.2f %6.3f %4.1f %4.1f %5.3f | %5d %5.1f%% %5.1f%% %5.1f%% | %2d/%d/%d/%d  | %4d %.3f'
          % (100 * r[0], r[1], r[2], r[3], r[4], r[5], r[6], 100 * r[7], 100 * r[8],
             100 * r[9] / len(R), r[9], r[10], r[11], r[12], r[13], r[14]))
