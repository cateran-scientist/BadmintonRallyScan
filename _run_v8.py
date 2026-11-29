# -*- coding: utf-8 -*-
"""全片跑 v8（hazard 断链 + 双击抑制），与 state 里的 v7 结果对比"""
import json
import sys
import threading
import time
import types

import numpy as np

import hit_gap
import rally_stream
import eval_hits

stub = types.ModuleType('app_server')
stub.STATE_LOCK = threading.RLock()
stub.get_state = lambda p: {'auto': [], 'auto_hits': [], 'detectedUntil': 0}
stub.save_state = lambda: None
sys.modules['app_server'] = stub

H, R, A7, G7 = eval_hits.load()
print('GAP(hazard) = %.2fs' % rally_stream.GAP)

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
t0 = time.time()
job.run()
el = time.time() - t0
print('跑完 %.1fs，视频 600s → %.1f× 实时，错误 %s' % (el, 600 / el, job.error))

A8 = np.array(sorted(t for t, _ in job._valid))
G8 = [(g['start'], g['end'], g['hits']) for g in job.segments]
S8 = {round(t, 2): round(s, 2) for t, s in job._valid}
json.dump(dict(gap=rally_stream.GAP, hits=[[round(t, 3), round(s, 3)] for t, s in job._valid],
               segs=[dict(start=g['start'], end=g['end'], hits=g['hits']) for g in job.segments],
               seconds=el), open('sig/run_v8.json', 'w'), ensure_ascii=False, indent=1)

eval_hits.report(H, R, A7, [(a, b) for a, b, *_ in G7], 'v7（state 现成）')
eval_hits.report(H, R, A8, [(a, b) for a, b, *_ in G8], 'v8（hazard 4.29s + 双击抑制）')

# 逐回合差异
Rr = R
h7 = sum(1 for r in Rr if max([eval_hits.overlap(r[0], r[1], g[0], g[1]) for g in
                               [(a, b) for a, b, *_ in G7]] or [0]) >= 0.45)
h8 = sum(1 for r in Rr if max([eval_hits.overlap(r[0], r[1], g[0], g[1]) for g in
                               [(a, b) for a, b, *_ in G8]] or [0]) >= 0.45)
print('\n回合覆盖：v7 %d/%d → v8 %d/%d' % (h7, len(Rr), h8, len(Rr)))

# 被 v8 丢掉的拍
dropped = [round(t, 2) for t in A7 if min(np.abs(A8 - t)) > 0.05]
print('v7 有、v8 没有的拍 %d 个：%s' % (len(dropped), dropped[:40]))
