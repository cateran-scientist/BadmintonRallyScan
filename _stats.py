# -*- coding: utf-8 -*-
import json
import numpy as np
import tune_stream as T

S = T.load()
hits = T.hits_of(S)
st = json.load(open('app_state.json', encoding='utf-8'))['p:\\tracknet\\annot.mp4']
M = sorted([tuple(x) for x in st['manual']])
Mm = []
for s, e in M:
    if Mm and s <= Mm[-1][1] + 0.05:
        Mm[-1][1] = max(Mm[-1][1], e)
    else:
        Mm.append([s, e])
M = [tuple(x) for x in Mm]
lead, tail = [], []
for s, e in M:
    ih = [t for t, _ in hits if s - 0.6 <= t <= e + 0.6]
    if ih:
        lead.append(s - ih[0])
        tail.append(e - ih[-1])
print('第一拍→标注起点: median %.2f p20 %.2f p80 %.2f min %.2f max %.2f'
      % (np.median(lead), np.percentile(lead, 20), np.percentile(lead, 80), min(lead), max(lead)))
print('最后一拍→标注终点: median %.2f p20 %.2f p80 %.2f min %.2f max %.2f'
      % (np.median(tail), np.percentile(tail, 20), np.percentile(tail, 80), min(tail), max(tail)))
print('n', len(lead))
print('lead', [round(x, 1) for x in lead])
print('tail', [round(x, 1) for x in tail])
