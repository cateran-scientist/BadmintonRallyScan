# -*- coding: utf-8 -*-
import json
import sys

d = json.load(open('app_state.json', encoding='utf-8'))
keys = [k for k in d if isinstance(d[k], dict)]
st = d[keys[0]]
M = sorted([tuple(x) for x in st['manual']])
A = sorted([(g['start'], g['end']) for g in st['auto']])


def ov(a, b, c, e):
    return max(0.0, min(b, e) - max(a, c))


print('idx  manual            auto              ds      de     dove')
ds_list, de_list = [], []
for i, (s, e) in enumerate(M, 1):
    best, bv = None, 0
    for g in A:
        v = ov(s, e, g[0], g[1])
        if v > bv:
            bv, best = v, g
    if not best:
        print('%3d %7.2f-%7.2f   --' % (i, s, e))
        continue
    if bv >= max(0.6, 0.35 * (e - s)):
        ds_list.append(best[0] - s)
        de_list.append(best[1] - e)
    print('%3d %7.2f-%7.2f  %7.2f-%7.2f  %+6.2f %+6.2f  %6.2f'
          % (i, s, e, best[0], best[1], best[0] - s, best[1] - e, bv))

print('matched %d/%d' % (len(ds_list), len(M)))
if ds_list:
    print('start delta mean %+.2f min %+.2f max %+.2f' % (sum(ds_list) / len(ds_list), min(ds_list), max(ds_list)))
    print('end   delta mean %+.2f min %+.2f max %+.2f' % (sum(de_list) / len(de_list), min(de_list), max(de_list)))
print('manual total %.0fs, auto total %.0fs' % (sum(e - s for s, e in M), sum(e - s for s, e in A)))
