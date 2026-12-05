# -*- coding: utf-8 -*-
"""阶段 B：hit / land / other 三类的特征分布对比。"""
import json
import numpy as np

ev = json.load(open('sig/ev_lib.json', encoding='utf-8'))
H = [e for e in ev if e['label'] == 'hit']
L = [e for e in ev if e['label'] == 'land']
O = [e for e in ev if e['label'] == 'other']
print('hit %d  land %d  other %d' % (len(H), len(L), len(O)))

FIELDS = ['rise_ms', 'rise0_ms', 'decay_ms', 'dur_ms', 'crest_db', 'rms_db', 'zcr',
          'centroid', 'flat', 'hf', 'lf', 'dmax', 'dmean']
print('\n%-12s %10s %10s %10s' % ('特征', 'hit中位', 'land中位', 'other中位'))
print('-' * 46)
for f in FIELDS:
    a = np.median([e[f] for e in H])
    b = np.median([e[f] for e in L])
    c = np.median([e for e in O] and [e[f] for e in O])
    print('%-12s %10.3f %10.3f %10.3f' % (f, a, b, c))

print('\n--- 逐特征 AUC（hit vs other，单特征）---')
def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    r = (a > b).astype(float) + 0.5 * (a == b)
    return float(r.mean())

for f in FIELDS:
    v = auc([e[f] for e in H], [e[f] for e in O])
    print('  %-12s AUC=%.3f  (hit>other 方向: %s)' % (f, v, '是' if v > 0.5 else '否，需取反'))

print('\n--- 频带抬升（dB）逐带对比 ---')
B = np.array([e['bands'] for e in H])
BL = np.array([e['bands'] for e in L])
BO = np.array([e['bands'] for e in O])
ef = np.geomspace(150, 7800, 25)
print('%-14s %8s %8s %8s' % ('频带 Hz', 'hit', 'land', 'other'))
for i in range(24):
    print('%-14s %8.2f %8.2f %8.2f' % ('%.0f-%.0f' % (ef[i], ef[i+1]),
                                        np.median(B[:, i]), np.median(BL[:, i]), np.median(BO[:, i])))
