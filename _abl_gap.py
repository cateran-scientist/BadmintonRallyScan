# -*- coding: utf-8 -*-
"""干净消融：同一份击球点，只改断链阈值；同一阈值，只改双击窗口"""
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

H, R, A7, G7 = eval_hits.load()


def run(gap, span):
    rally_stream.DOUBLE_SPAN = span
    j = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
    j.gap = gap
    j.run()
    A = np.array(sorted(t for t, _ in j._valid))
    G = [(g['start'], g['end'], g['hits']) for g in j.segments]
    rec = float(np.mean([np.min(np.abs(A - h)) <= 0.35 for h in H]))
    h, m, ms, f = eval_hits.eval_rally(R, G)
    f1 = 2 * h / max(1, 2 * h + m + ms + f)
    return dict(n=len(A), rec=rec, h=h, m=m, ms=ms, f=f, f1=f1, segs=len(G), A=A)


print('gap   span   拍  ±0.35检测率   命中/合并/漏/误   段数  F1')
for gap, span in ((4.60, 0.45), (4.29, 0.45), (3.50, 0.45), (2.20, 0.45), (4.29, 0.00)):
    r = run(gap, span)
    print('%.2f  %.2f  %3d  %.1f%%      %d/%d/%d/%d       %d   %.3f'
          % (gap, span, r['n'], 100 * r['rec'], r['h'], r['m'], r['ms'], r['f'], r['segs'], r['f1']))
    sys.stdout.flush()
