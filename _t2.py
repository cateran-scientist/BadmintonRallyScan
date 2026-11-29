# -*- coding: utf-8 -*-
"""离线跑一遍并保存信号，便于后续分析"""
import json
import pickle
import shutil
import time

import app_server
import rally_stream as RS

PATH = r'P:\tracknet\annot.mp4'
shutil.copy('app_state.json', 'app_state.testbak.json')
app_server.STATE = app_server.load_state()
app_server.CURRENT['path'] = PATH
st = app_server.get_state(PATH)
st['auto'] = []
st['detectedUntil'] = 0.0

info = app_server.probe(PATH)
job = RS.DetectJob(PATH, 0.0, info['duration'])
t0 = time.time()
job.start()
while job.is_alive():
    time.sleep(5)
print('done in %.1fs segs=%d err=%s' % (time.time() - t0, len(job.segments), job.error))
pickle.dump({'hits': job._hits_cache if hasattr(job, '_hits_cache') else None,
             'raw': job.raw, 'motion': job.motion, 'motion_all': job.motion_all,
             'mt': job._mt, 'mn': job._mn, 'ma': job._ma,
             'core': job._valid, 'segs': job.segments}, open('sig/run_cur.pkl', 'wb'))
print('saved sig/run_cur.pkl')
