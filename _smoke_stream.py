# -*- coding: utf-8 -*-
"""烟雾测试：不启动服务，直接跑 DetectJob 的前 N 秒，看 hazard 接线是否正常"""
import sys
import time
import types

import rally_stream
import hit_gap

# 桩掉 app_server，避免真的起服务/写 state
stub = types.ModuleType('app_server')
stub.STATE_LOCK = __import__('threading').RLock()
stub.get_state = lambda p: {'auto': [], 'auto_hits': [], 'detectedUntil': 0}
stub.save_state = lambda: None
sys.modules['app_server'] = stub

print('GAP 由 hazard 推出 = %.2fs (detect_rate=%.2f, tau=%.2f)' % (GAPV := rally_stream.GAP,
                                                            hit_gap.DETECT_RATE, hit_gap.TAU))
for r in (0.51, 0.8, 0.95):
    print('  若检测率提到 %.2f → 断点 %.2fs' % (r, hit_gap.cut_point(r)))

job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 90.0)
t0 = time.time()
job.run()
print('耗时 %.1fs  错误 %s' % (time.time() - t0, job.error))
print('检测到 击球 %d 个 / 段 %d 个' % (len(job._valid), len(job.segments)))
for g in job.segments:
    print('  段 %.2f - %.2f  (%.2fs, %d 拍)' % (g['start'], g['end'], g['duration'], g['hits']))
print('击球时刻:', [round(t, 2) for t, _ in job._valid])
