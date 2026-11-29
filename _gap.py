# -*- coding: utf-8 -*-
"""检查指定区间内的 core 击球与近场运动量，评估"长空档切分"规则"""
import pickle

import numpy as np

D = pickle.load(open('sig/run_cur.pkl', 'rb'))
MT, MN, MA = D['mt'], D['mn'], D['ma']
core = D['core']
segs = D['segs']
print('segs=%d core=%d' % (len(segs), len(core)))
for g in segs:
    print('  %7.2f-%7.2f %5.2f s hits=%s' % (g['start'], g['end'], g['end'] - g['start'], g['hits']))

print('\n每个段内相邻 core 击球的最大间隔：')
for g in segs:
    hs = [t for t, _ in core if g['start'] - 0.5 <= t <= g['end'] + 0.5]
    if len(hs) < 2:
        print('  %7.2f-%7.2f  只有 %d 拍' % (g['start'], g['end'], len(hs)))
        continue
    gaps = [(hs[i + 1] - hs[i], hs[i], hs[i + 1]) for i in range(len(hs) - 1)]
    gaps.sort(reverse=True)
    top = ['%.2f@%.1f' % (d, a) for d, a, b in gaps[:3]]
    print('  %7.2f-%7.2f  n=%2d  最大间隔: %s' % (g['start'], g['end'], len(hs), ', '.join(top)))

print('\n重点区间 340-372 的 core 击球与运动量：')
for t, st in core:
    if 335 <= t <= 375:
        i = int(np.searchsorted(MT, t))
        print('   hit %7.2f  strength %.2f  near %.3f' % (t, st, MN[i] if i < len(MN) else -1))
i0 = int(np.searchsorted(MT, 346))
i1 = int(np.searchsorted(MT, 372))
for k in range(i0, i1, 5):
    print('   t=%6.1f  near=%.4f  all=%.4f' % (MT[k], MN[k], MA[k]))
