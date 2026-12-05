# -*- coding: utf-8 -*-
"""跑一次真实 DetectJob（全片），把 _segment 的输入 dump 成 npz，供秒级参数扫描用。

用法: venv/Scripts/python.exe _t_segdump.py
"""
import os, sys, threading, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rally_stream as RS

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = {'auto': [], 'auto_hits': [], 'detectedUntil': 0, 'coverage': []}
stub = types.ModuleType('app_server')
stub.STATE_LOCK = threading.RLock()
stub.get_state = lambda p: STATE
stub.save_state = lambda: None
stub.merge_signal_track = lambda *a, **k: None
sys.modules['app_server'] = stub

CAP = {}
orig = RS.DetectJob._segment
def patched(self, hits, end_bound, final=False):
    if final:
        CAP['hits'] = [(float(t), float(s)) for t, s in hits]
        with self._m_lock:
            CAP['mt'] = np.array(self._mt); CAP['mn'] = np.array(self._mn); CAP['ma'] = np.array(self._ma)
        CAP['pass_start'] = float(self.pass_start)
        CAP['end_bound'] = float(end_bound)
        CAP['gap'] = float(self.gap)
    return orig(self, hits, end_bound, final)
RS.DetectJob._segment = patched

job = RS.DetectJob(os.path.join(ROOT, 'annot.mp4'), 0.0, 600.63)
job.start(); job.join(1200)
if not CAP:
    print('没抓到 final 调用，error=%s' % getattr(job, 'error', None)); sys.exit(1)
np.savez(os.path.join(ROOT, 'sig', 'segdump.npz'),
         hits=np.array(CAP['hits'], float),
         mt=CAP['mt'], mn=CAP['mn'], ma=CAP['ma'],
         pass_start=CAP['pass_start'], end_bound=CAP['end_bound'], gap=CAP['gap'])
print('dump 完成: 候选 %d  运动帧 %d  pass_start %.2f  end_bound %.2f  gap %.2f'
      % (len(CAP['hits']), len(CAP['mt']), CAP['pass_start'], CAP['end_bound'], CAP['gap']))
