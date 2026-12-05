# -*- coding: utf-8 -*-
"""跑一次全片，把运动量数组 + 全部音频候选 + 门控结果落盘，
之后门控参数（STRENGTH/NEAR_PEAK/ALL_PEAK/NEAR_MIN）可以在离线扫，不用重新解码。"""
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

H, R, _, _ = eval_hits.load()

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
t0 = time.time()
job.run()
el = time.time() - t0
print('跑完 %.1fs（%.1f× 实时），错误 %s' % (el, 600 / el, job.error))

with job._m_lock:
    mt, mn, ma = job._mt.copy(), job._mn.copy(), job._ma.copy()
with job._a_lock:
    rises = np.array(job.rises_by_pass.get(0, []), float)
A = np.array(sorted(t for t, _ in job._valid))
G = [(g['start'], g['end'], g['hits']) for g in job.segments]
np.savez('sig/run_v9.npz', mt=mt, mn=mn, ma=ma, rises=rises,
         hits=A, segs=np.array([[g[0], g[1], g[2]] for g in G]),
         gap=rally_stream.GAP, seconds=el)
json.dump(dict(segs=[dict(start=g['start'], end=g['end'], hits=g['hits']) for g in job.segments]),
          open('sig/run_v9.json', 'w'), ensure_ascii=False, indent=1)

eval_hits.report(H, R, A, [(a, b) for a, b, _ in G], 'v9（新音频前端）')
gi = eval_hits.gap_compliance(A, [(a, b) for a, b, _ in G])
print('  回合内间隔 %d 个，合规 %.0f%%，<0.45s 双击 %d' % (gi['n'], 100 * gi.get('ok', 0), gi['double']))
