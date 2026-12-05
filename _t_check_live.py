# -*- coding: utf-8 -*-
"""核对重启后的 8766 服务：视频能打开、人标/机标数据还在、画面轨道还在。"""
import json
import urllib.request

BASE = 'http://127.0.0.1:8766'


def get(p):
    with urllib.request.urlopen(BASE + p, timeout=20) as r:
        return json.loads(r.read().decode('utf-8'))


def post(p, obj):
    req = urllib.request.Request(BASE + p, data=json.dumps(obj).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode('utf-8'))


info = post('/api/open', {'path': r'P:\tracknet\annot.mp4'})
v = info.get('video') or {}
s = info.get('state') or {}
print('open 取消:', info.get('cancelled'), ' 错误:', info.get('error'))
print('视频:', v.get('vcodec'), v.get('duration'), 's  可直接播:', info.get('playable'),
      ' 转码副本:', bool(info.get('proxyToken')))
print('人标 回合/击球/球落:', len(s.get('manual') or []), len(s.get('hits') or []),
      len(s.get('landings') or []))
print('机标 回合/击球:', len(s.get('auto') or []), len(s.get('auto_hits') or []))
print('覆盖账本:', len(s.get('coverage') or []), '段')

vh = get('/api/vhit')
print('画面轨道 曲线点:', vh.get('n_pt'), ' 峰点:', vh.get('n_event'),
      ' 生成于:', vh.get('saved'))
