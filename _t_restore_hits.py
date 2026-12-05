# -*- coding: utf-8 -*-
"""人标击球恢复：20:24:53 另一会话的测试把 hits 清空过（85 拍 → 0），
用户当时正在从头上重新标。这里把 20:21 的备份和当前重标的合并回去。

合并规则：当前（刚标的）优先；备份里距离当前 >0.08s 的才补进来，避免同一拍记两遍。
"""
import json
import shutil
import time
import urllib.request

BASE = 'http://127.0.0.1:8766'
STATE = 'app_state.json'
BAK = 'state_backups/app_state-20261129-202150.json'      # hits=85 拍
TOL = 0.08


def post(p, body):
    req = urllib.request.Request(BASE + p, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def entry(d):
    for k, v in d.items():
        if isinstance(k, str) and k.startswith('p:') and 'annot' in k:
            return v
    raise SystemExit('找不到 annot.mp4 的状态')


cur_state = entry(json.load(open(STATE, encoding='utf-8')))
bak_state = entry(json.load(open(BAK, encoding='utf-8')))

cur = sorted(float(x) for x in cur_state.get('hits', []))
bak = sorted(float(x) for x in bak_state.get('hits', []))
merged = list(cur)
added = 0
for t in bak:
    if not any(abs(t - c) <= TOL for c in merged):
        merged.append(t)
        added += 1
merged.sort()

print('当前重标: %d 拍   备份: %d 拍   合并后: %d 拍（从备份补回 %d 拍）'
      % (len(cur), len(bak), len(merged), added))

# 先给当前状态留一份快照
stamp = time.strftime('%Y%m%d-%H%M%S')
shutil.copy2(STATE, 'state_backups/app_state-before-hit-restore-%s.json' % stamp)
print('已快照: state_backups/app_state-before-hit-restore-%s.json' % stamp)

r = post('/api/manual', {
    'manual': cur_state.get('manual', []),
    'hits': merged,
    'neg_hits': cur_state.get('neg_hits', []),
    'landings': cur_state.get('landings', []),
    'force_keys': ['hits'],
})
print('写回结果:', r)

st = post('/api/state', {}) if False else json.load(urllib.request.urlopen(BASE + '/api/state', timeout=30))
print('服务端现在: 人工回合=%d 人工击球=%d 干扰=%d 球落=%d'
      % (len(st['manual']), len(st['hits']), len(st['neg_hits']), len(st.get('landings', []))))
print('时间范围: %.2f – %.2f s' % (st['hits'][0], st['hits'][-1]))
