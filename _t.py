# -*- coding: utf-8 -*-
"""离线跑一遍新检测器（不经过 HTTP）"""
import json
import shutil
import sys
import time

import app_server
import rally_stream as RS

PATH = r'P:\tracknet\annot.mp4'
start = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0

shutil.copy('app_state.json', 'app_state.testbak.json')
app_server.STATE = app_server.load_state()
app_server.CURRENT['path'] = PATH
st = app_server.get_state(PATH)
st['auto'] = []
st['detectedUntil'] = 0.0

info = app_server.probe(PATH)
job = RS.DetectJob(PATH, start, info['duration'])
t0 = time.time()
job.start()
while job.is_alive():
    time.sleep(3)
    print('  %.0fs  proc=%.0f  prog=%.2f  segs=%d  %s' % (
        time.time() - t0, job.video_t, job.status()['progress'],
        len(st['auto']), job.error or ''), flush=True)
print('done in %.1fs, segments=%d, err=%s' % (time.time() - t0, len(st['auto']), job.error))
for g in st['auto']:
    print('  %7.2f-%7.2f %5.2fs hits=%s' % (g['start'], g['end'],
                                            g['end'] - g['start'], g.get('hits')))
json.dump({k: v for k, v in st.items()}, open('sig/test_result.json', 'w'), ensure_ascii=False)
