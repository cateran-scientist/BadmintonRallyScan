# -*- coding: utf-8 -*-
import json
P = json.load(open('P:/tracknet/_tmp_pair640_out.json', encoding='utf-8'))
ts = [p['t'] for p in P]
print('t range', min(ts), max(ts), 'n', len(ts))
for lo, hi in ((16.5, 18.5), (23.9, 24.9), (26.0, 27.6)):
    print(lo, hi, sum(1 for t in ts if lo <= t < hi))
print()
print('sample hsrc/h256/h640:')
for p in P[:8]:
    print(p['t'], p['hsrc'], p['h256'], p['h640'], p['cont'])
print()
# 640 框高 vs 源框：是否系统性矮
d = []
for p in P:
    for i in range(2):
        if p['h256'][i] > 0:
            d.append(p['h640'][i] / p['h256'][i])
d.sort()
print('h640/h256 中位 %.3f 均值 %.3f min %.3f max %.3f' % (d[len(d)//2], sum(d)/len(d), d[0], d[-1]))
d2 = []
for p in P:
    for i in range(2):
        d2.append(p['h256'][i] / p['hsrc'][i] if p['h256'][i] > 0 else 0)
d2.sort()
print('h256/hsrc 中位 %.4f 均值 %.4f  max %.4f' % (d2[len(d2)//2], sum(d2)/len(d2), d2[-1]))
