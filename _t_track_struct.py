# -*- coding: utf-8 -*-
import json
import os

p = r'P:\tracknet\sig\pose_tracks_ylp640_256.json.bak_20261209'
with open(p, encoding='utf-8') as f:
    j = json.load(f)
rows = j['rows']
print('顶层键:', [k for k in j.keys() if k != 'rows'])
print('rows 数:', len(rows))
print('第 0 行键:', list(rows[0].keys()))
for i in (0, 1, 2, 100, 1000, 5099):
    r = rows[i]
    print('  rows[%d] t=%r  dets=%d  ids=%s' % (
        i, r.get('t'), len(r.get('dets') or []),
        [d.get('id') for d in (r.get('dets') or [])][:8]))
ts = [r.get('t') for r in rows]
print('t 的不同取值个数:', len(set(ts)))
print('t 前 5:', ts[:5], ' 后 5:', ts[-5:])
print('det 键:', list(rows[0]['dets'][0].keys()))
