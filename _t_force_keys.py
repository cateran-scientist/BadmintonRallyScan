# -*- coding: utf-8 -*-
"""验证：清除某一类时，豁免范围只限那一类，不会连带覆盖别的标注。

跑法：PORT=8830 venv/Scripts/python.exe _dev_serve_test.py   （另开一个终端）
      venv/Scripts/python.exe _t_force_keys.py
"""
import json
import urllib.request

BASE = 'http://127.0.0.1:%s' % (__import__('os').environ.get('PORT', '8830'))


def post(path, body):
    req = urllib.request.Request(BASE + path, method='POST',
                                 data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def state():
    with urllib.request.urlopen(BASE + '/api/state') as r:
        return json.loads(r.read().decode())


# 先铺 30 拍击球
st = state()
print('起始 hits', len(st['hits']))
hits = [round(1.0 + i * 0.5, 2) for i in range(30)]
code, j = post('/api/manual', {'manual': st['manual'], 'hits': hits,
                               'neg_hits': [], 'landings': [], 'force_keys': []})
print('铺 30 拍 ->', code, j.get('hits'), 'landings', j.get('landings'))

# 1) 旧标签页：只清球落，但顺手带了个很旧的 hits 列表 → 应该被拦下，hits 不动
code, j = post('/api/manual', {'manual': st['manual'], 'hits': [1.0],
                               'neg_hits': [], 'landings': [12.5], 'force_keys': ['landings']})
print('旧页清球落 ->', code, j.get('error', ''))
st = state()
print('   事后 hits', len(st['hits']), 'landings', st['landings'])
assert len(st['hits']) == 30, '击球被误清了！'
assert st['landings'] == [], '球落没写进去（被整条请求挡了）'

# 2) 正常清球落：hits 照原样写回
code, j = post('/api/manual', {'manual': st['manual'], 'hits': st['hits'],
                               'neg_hits': [], 'landings': [12.5, 30.25], 'force_keys': ['landings']})
print('正常标球落 ->', code, j.get('hits'), 'landings', j.get('landings'))
st = state()
print('   事后 hits', len(st['hits']), 'landings', st['landings'])
assert len(st['hits']) == 30 and st['landings'] == [12.5, 30.25]

# 3) 真的清空球落：只有 landings 豁免
code, j = post('/api/manual', {'manual': st['manual'], 'hits': st['hits'],
                               'neg_hits': [], 'landings': [], 'force_keys': ['landings']})
st = state()
print('清空球落 ->', code, 'hits', len(st['hits']), 'landings', st['landings'])
assert len(st['hits']) == 30 and st['landings'] == []

# 4) 真的要清击球：hits 豁免才放行
code, j = post('/api/manual', {'manual': st['manual'], 'hits': [],
                               'neg_hits': [], 'landings': st['landings'], 'force_keys': ['hits']})
st = state()
print('清空击球 ->', code, 'hits', len(st['hits']), 'manual', len(st['manual']))
assert len(st['hits']) == 0 and len(st['manual']) == len(st['manual'])

# 5) 老前端兼容：只发 force=true 时整体豁免
code, j = post('/api/manual', {'manual': st['manual'], 'hits': [3.0],
                               'neg_hits': [], 'landings': [], 'force': True})
st = state()
print('老前端 force=true ->', code, 'hits', len(st['hits']))
assert len(st['hits']) == 1

print('\n全部通过 ✔')
