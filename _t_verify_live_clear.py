# -*- coding: utf-8 -*-
"""验证运行中的 8766 服务确实加载了「清除也清画面」的新代码。

用一个**没有任何数据**的视频当靶子（pilot3min.mp4：人标/机标全是 0），
所以点「清除」不会毁掉任何东西；测完把 annot.mp4 重新打开。
"""
import json
import time
import urllib.request

BASE = 'http://127.0.0.1:8766'
TEST_VIDEO = r'P:\tracknet\pilot3min.mp4'
REAL_VIDEO = r'P:\tracknet\annot.mp4'


def get(p):
    with urllib.request.urlopen(BASE + p, timeout=20) as r:
        return json.loads(r.read().decode('utf-8'))


def post(p, obj=None):
    data = json.dumps(obj or {}).encode('utf-8')
    req = urllib.request.Request(BASE + p, data=data,
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode('utf-8'))


for _ in range(40):
    try:
        get('/api/state')
        break
    except Exception:
        time.sleep(0.3)
print('服务已就绪')

info = post('/api/open', {'path': TEST_VIDEO})
if info.get('cancelled') or info.get('error'):
    print('打开靶子视频失败：', info.get('error'), info.get('cancelled'))
else:
    st = info.get('state') or {}
    print('靶子视频已打开（人标 %d / 机标 %d / 覆盖 %d 段，全是 0 才安全）'
          % (len(st.get('manual') or []), len(st.get('auto') or []),
             len(st.get('coverage') or [])))

    r = post('/api/auto/clear')
    print('清除返回:', json.dumps(r, ensure_ascii=False))
    has = 'vhit_backup' in r
    print('=> 服务端新代码已生效:', has)

    vh = get('/api/vhit')
    print('靶子视频的画面轨道: n_pt =', vh.get('n_pt'), '（0 = 没有画面缓存，符合预期）')

# 把真实视频重新打开，恢复服务状态
info = post('/api/open', {'path': REAL_VIDEO})
st = info.get('state') or {}
print('真实视频已重新打开:', info.get('name'), '| 人标', len(st.get('manual') or []),
      len(st.get('hits') or []), len(st.get('landings') or []),
      '| 机标', len(st.get('auto') or []), len(st.get('auto_hits') or []))
vh = get('/api/vhit')
print('annot.mp4 画面轨道仍在: n_pt =', vh.get('n_pt'), ' n_event =', vh.get('n_event'))
