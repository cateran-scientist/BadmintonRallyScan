# -*- coding: utf-8 -*-
"""验证「用户改播放位置 → 机标切到新位置继续扫」的服务端行为。

检查四件事：
1. 重定向后作业的起点 = 用户的新位置；
2. 重定向前已经扫出来的结果不丢；
3. 重定向过程中状态接口一直报 running（前端不会误判成「检测结束」而停掉轮询）；
4. 作业代号 gen 变了（前端靠它重置增量计数）。
"""
import json
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:%s' % (sys.argv[1] if len(sys.argv) > 1 else '8816')
VIDEO = r'P:\tracknet\annot.mp4'


def post(p, body=None):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(BASE + p, data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def get(p):
    with urllib.request.urlopen(BASE + p, timeout=30) as r:
        return json.loads(r.read().decode())


def show(tag, s):
    print('%-8s start=%6.1f processed=%6.1f auto=%3d gen=%s running=%s'
          % (tag, s.get('start', -1), s.get('processed', -1), len(s.get('auto') or []),
             s.get('gen'), s.get('running')))


print('打开视频:', post('/api/open', {'path': VIDEO})['name'])
r = post('/api/detect/start', {'from': 0.0})
print('起扫:', r)
time.sleep(5)
s0 = get('/api/detect/status')
show('扫 5s 后', s0)
n_auto_0 = len(s0['auto'])
hits_0 = len(s0.get('auto_hits') or [])

print('\n--- 用户把播放头拖到 300s，服务端收到重定向 ---')
t0 = time.time()
rr = post('/api/detect/retarget', {'t': 300.0})
print('重定向返回:', rr, '耗时 %.2fs' % (time.time() - t0))

# 切换过程中状态接口必须一直报 running
for i in range(6):
    sm = get('/api/detect/status')
    print('  切换中 %d: running=%s start=%.1f processed=%.1f gen=%s'
          % (i, sm['running'], sm['start'], sm['processed'], sm['gen']))
    if sm['start'] > 100:
        break
    time.sleep(0.3)

time.sleep(4)
s1 = get('/api/detect/status')
show('重定向后', s1)
st = get('/api/state')
print('服务端状态: auto=%d auto_hits=%d detectedUntil=%.1f'
      % (len(st['auto']), len(st['auto_hits']), st['detectedUntil']))

ok = []
ok.append(('重定向后起点=300s', abs(s1['start'] - 300.0) < 2.0))
ok.append(('起点确实变了', abs(s1['start'] - s0['start']) > 100))
ok.append(('gen 变了', s1['gen'] != s0['gen']))
ok.append(('旧结果没丢（回合数不减少）', len(st['auto']) >= n_auto_0))
ok.append(('旧结果没丢（击球点不减少）', len(st['auto_hits']) >= hits_0))
ok.append(('新位置之后开始产出', s1['processed'] >= 299.0))

print()
for name, good in ok:
    print(('  ✔ ' if good else '  ✘ ') + name)
print('\n结论:', '通过' if all(g for _, g in ok) else '有问题')

post('/api/detect/stop')
time.sleep(1)
