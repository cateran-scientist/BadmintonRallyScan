# -*- coding: utf-8 -*-
"""张华的 #2 为什么同人距离大到 14~20？查它的关键点置信度剖面（腿是不是常年看不见）
"""
import json

import numpy as np

d = json.load(open('P:/tracknet/sig/pose_tracks_ylp640_256.json', encoding='utf-8'))
KP = ['nose', 'eyeL', 'eyeR', 'earL', 'earR', 'shoL', 'shoR', 'elbL', 'elbR', 'wriL', 'wriR',
      'hipL', 'hipR', 'kneeL', 'kneeR', 'ankL', 'ankR']
acc = {}
cnt = {}
for r in d['rows']:
    for e in r['dets']:
        i = e['id']
        kp = np.array(e['kpts'], float)
        c = kp[:, 2] if kp.shape[1] >= 3 else np.ones(len(kp))
        acc.setdefault(i, []).append(c)
        cnt[i] = cnt.get(i, 0) + 1

print('%-6s %-6s %s' % ('号', '框数', '  '.join('%-5s' % k for k in KP[:17])))
for i in (2, 6, 31, 32, 1, 3, 28, 43):
    if i not in acc:
        continue
    A = np.array(acc[i])
    m = A.mean(0)[:17]
    print('%-6d %-6d %s' % (i, cnt[i], '  '.join('%.2f ' % v for v in m)))
