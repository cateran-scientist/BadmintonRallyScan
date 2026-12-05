# -*- coding: utf-8 -*-
"""验证「机标 → 清除」能把「机标击球（画面）」一起清掉。

隔离跑：独立端口 + 独立状态文件 + 独立 sig 缓存目录，
绝不碰真实的 app_state.json 和 sig/vhit_*.json。
"""
import json
import os
import shutil
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(ROOT, 'annot.mp4')
PORT = int(os.environ.get('PORT', '8841') or 8841)

sys.argv.append('--no-fw')
sys.argv.append('--no-browser')

import app_server

TMP = tempfile.mkdtemp(prefix='clrt_')
app_server.SIGNAL_DIR = os.path.join(TMP, 'sig')
os.makedirs(app_server.SIGNAL_DIR, exist_ok=True)
app_server.STATE_FILE = os.path.join(TMP, 'app_state.test.json')
app_server.PORT_DEFAULT = PORT
app_server.free_port.__defaults__ = (PORT, 40)

# 把真实的画面分析缓存复制进隔离目录（文件名 = sha1(key_of(视频路径)) 前 16 位）
import hashlib
key = hashlib.sha1(app_server.key_of(VIDEO).encode()).hexdigest()[:16]
print('key =', key)
for nm in ('vhit_%s.json' % key, 'signal_%s.json' % key):
    src = os.path.join(ROOT, 'sig', nm)
    if os.path.isfile(src):
        shutil.copy2(src, os.path.join(app_server.SIGNAL_DIR, nm))
        print('seed', nm, os.path.getsize(src), 'bytes')

# 起服务（线程里跑），只测这一个接口
import threading
threading.Thread(target=app_server.main, daemon=True).start()


def get(url):
    with urllib.request.urlopen('http://127.0.0.1:%d%s' % (PORT, url), timeout=10) as r:
        return json.loads(r.read().decode('utf-8'))


def post(url, obj):
    req = urllib.request.Request('http://127.0.0.1:%d%s' % (PORT, url),
                                 data=json.dumps(obj).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode('utf-8'))


import time
for _ in range(60):
    try:
        get('/api/state')
        break
    except Exception:
        time.sleep(0.2)

post('/api/open', {'path': VIDEO})
j = get('/api/vhit')
print('清除前 vhit: n_pt =', j.get('n_pt'), ' n_event =', j.get('n_event'))
assert j.get('n_pt', 0) > 0, '隔离目录里没有画面数据，测试无从做起'

r = post('/api/auto/clear', {})
print('clear 返回:', json.dumps(r, ensure_ascii=False))

j2 = get('/api/vhit')
print('清除后 vhit: n_pt =', j2.get('n_pt'), ' n_event =', j2.get('n_event'))
assert j2.get('n_pt', 0) == 0, '画面数据没清掉！'

bak = r.get('vhit_backup')
print('备份路径:', bak)
assert bak and os.path.isfile(bak), '没有生成备份文件'
bj = json.load(open(bak, encoding='utf-8'))
print('备份里 n_event =', len(bj.get('events') or []), ' score 点数 =', len(bj.get('score') or []))
assert len(bj.get('events') or []) == j.get('n_event'), '备份内容不对'

# 真实文件不能被动过
real = os.path.join(ROOT, 'sig', 'vhit_%s.json' % key)
print('真实 vhit 还在:', os.path.isfile(real), os.path.getsize(real) if os.path.isfile(real) else '-')

print('\n通过：清除会把「机标击球（画面）」清掉，并留下可恢复的备份。')
shutil.rmtree(TMP, ignore_errors=True)
