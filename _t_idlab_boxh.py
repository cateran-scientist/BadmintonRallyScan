# -*- coding: utf-8 -*-
"""C（白化欧氏 68）在 20 帧口径的 7 个错全落在「张华」一个人身上
   → 查这些号的框高（=离机位远近），看是不是「远端小目标」这个已知瓶颈
"""
import json
import statistics as st

d = json.load(open('P:/tracknet/sig/pose_tracks_ylp640_256.json', encoding='utf-8'))
h = {}
w = {}
for r in d['rows']:
    for e in r['dets']:
        bb = e['bbox']
        h.setdefault(e['id'], []).append(bb[3] - bb[1])
        w.setdefault(e['id'], []).append(bb[2] - bb[0])

ids = [2, 6, 31, 32, 12, 19, 1, 3, 25, 27, 28, 43, 22, 30, 34, 36]
print('%-6s %-8s %-8s %-8s' % ('号', '框高中位', '框高p10', '框数'))
for i in ids:
    if i not in h:
        print('%-6d  （无检出）' % i)
        continue
    print('#%-5d %-8.3f %-8.3f %-8d' % (i, st.median(h[i]), sorted(h[i])[int(len(h[i]) * .1)], len(h[i])))

allh = [v for k, vs in h.items() for v in vs]
print('\n全片框高中位 %.3f  p10 %.3f' % (st.median(allh), sorted(allh)[int(len(allh) * .1)]))
