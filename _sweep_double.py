# -*- coding: utf-8 -*-
"""扫双击抑制窗口：0.30 / 0.35 / 0.40 / 0.45 / 0.50，看击球检测率与回合 F1 的取舍"""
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

H, R, A7, G7 = eval_hits.load()
print('span  拍  ±0.35检测率  回合(命中/合并/漏/误)  F1')
for span in (0.30, 0.35, 0.40, 0.45, 0.50, 0.99):
    rally_stream.DOUBLE_SPAN = span
    job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
    job.run()
    A = np.array(sorted(t for t, _ in job._valid))
    G = [(g['start'], g['end'], g['hits']) for g in job.segments]
    rec = float(np.mean([np.min(np.abs(A - h)) <= 0.35 for h in H])) if len(A) else 0
    rec5 = float(np.mean([np.min(np.abs(A - h)) <= 0.50 for h in H])) if len(A) else 0
    h, m, ms, f = eval_hits.eval_rally(R, G)
    f1 = 2 * h / max(1, 2 * h + m + ms + f)
    print('%.2f  %3d  %.1f%% (%.1f%%)   %d/%d/%d/%d   %.3f' % (span, len(A), 100 * rec,
                                                               100 * rec5, h, m, ms, f, f1))
    sys.stdout.flush()
