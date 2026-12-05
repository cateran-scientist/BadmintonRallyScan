# -*- coding: utf-8 -*-
"""验证「服务端有机标作业在跑时，打开视频不再被挡死」这个修复（隔离端口 8836）。"""
import json
import time
import urllib.request

BASE = 'http://127.0.0.1:8836'
VIDEO = r'P:\tracknet\_t\probe.mp4'
OTHER = r'P:\tracknet\annot.mp4'


def post(path, body=None):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode('utf-8', 'ignore'))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode('utf-8', 'ignore'))


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=20) as r:
        return r.status, json.loads(r.read().decode('utf-8', 'ignore'))


print('1) 打开测试视频', post('/api/open', {'path': VIDEO})[0])
print('2) 启动检测   ', post('/api/detect/start', {'from': 0}))
time.sleep(1.5)
code, st = get('/api/detect/status')
print('3) 状态 running=%s job_path=%s stopped=%s' %
      (st.get('running'), st.get('job_path'), st.get('stopped')))

code, j = post('/api/open', {'path': VIDEO})
print('4) 同一个视频再打开 → HTTP %s（修复前是 409 挡住）' % code)

code, j = post('/api/open', {'path': OTHER})
print('5) 换别的视频 → HTTP %s error=%s det.running=%s' %
      (code, j.get('error'), (j.get('det') or {}).get('running')))

print('6) 终止检测   ', post('/api/detect/stop'))
time.sleep(2.0)
code, st = get('/api/detect/status')
print('7) 终止后 running=%s（应为 False）gapfill=%s' % (st.get('running'), st.get('gapfill')))
time.sleep(2.0)
code, st2 = get('/api/detect/status')
print('8) 再等 2 秒 running=%s（不该被自动重启）processed=%s' %
      (st2.get('running'), st2.get('processed')))

print('9) 终止后打开别的视频 → HTTP %s（应放行）' % post('/api/open', {'path': OTHER})[0])
print('10) 重新开始检测（解除终止禁令）', post('/api/detect/start', {'from': 0})[0])
time.sleep(1.0)
code, st3 = get('/api/detect/status')
print('11) 重新开始后 running=%s' % st3.get('running'))
post('/api/detect/stop')
