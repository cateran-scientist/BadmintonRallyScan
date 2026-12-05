# -*- coding: utf-8 -*-
"""阶段 P：干净段完整标注学习 + 严格评估。"""
import json
import numpy as np
import vp_evt as E
import vp_lib8 as L8

SR = 48000
CLEAN_END = 170.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
HITS = np.array(sorted(float(v) for v in d['hits']))
LAND = np.array(sorted(float(v) for v in d['landings']))
RALLY = np.array(sorted(float(a) for a, b in d['manual']))
HITS = HITS[HITS < CLEAN_END]
LAND = LAND[LAND < CLEAN_END]
RALLY = RALLY[RALLY < CLEAN_END]
print('干净段(0-%.0fs)：人标击球 %d，落地 %d，回合起点 %d'
      % (CLEAN_END, len(HITS), len(LAND), len(RALLY)))

x, sr = E.read_wav('sig/clean48_175s.wav')
Lm, hop, fb, f = L8.logmel(x, sr)
print('logmel', Lm.shape)

# 严格候选：宽带通量峰 + 严格阈值
flux = L8.flux_of(Lm)
for K in (2.5, 3.0, 3.5):
    peaks, s = L8.peak_pick(flux, hop, sr, k=K, bg_ms=300, min_gap_ms=80)
    t_pk = (peaks * hop + 512) / sr
    cov = np.array([np.min(np.abs(t_pk - h)) for h in HITS])
    print('  k=%.1f → %4d 个候选, 击球覆盖 ±0.08s %d/%d'
          % (K, len(t_pk), int((cov <= 0.08).sum()), len(HITS)))

K = 2.2
peaks, s = L8.peak_pick(flux, hop, sr, k=K, bg_ms=300, min_gap_ms=80)
t_pk = (peaks * hop + 512) / sr
print('\n用 k=%.1f：%d 个候选' % (K, len(t_pk)))

rows = []
for t in t_pk:
    fe = L8.event_feats(x, sr, t, Lm, hop, fb, f)
    if fe:
        r = dict(t=float(t), **fe)
        dh = float(np.min(np.abs(HITS - t)))
        dl = float(np.min(np.abs(LAND - t)))
        r['dh'] = dh
        r['dl'] = dl
        r['label'] = 'hit' if (dh <= 0.08 and dh <= dl) else ('land' if dl <= 0.08 else 'other')
        rows.append(r)

from collections import Counter
print('标注:', Counter(r['label'] for r in rows))
json.dump(rows, open('sig/lib8_rows.json', 'w'), ensure_ascii=False)

H = [r for r in rows if r['label'] == 'hit']
Lr = [r for r in rows if r['label'] == 'land']
O = [r for r in rows if r['label'] == 'other']


def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    return float(((a > b).astype(float) + 0.5 * (a == b)).mean())


print('\n%-12s %10s %10s %10s %9s' % ('特征', 'hit中位', 'land中位', 'other中位', 'AUC'))
print('-' * 56)
for fl in L8.FEATS:
    a = np.median([r[fl] for r in H])
    b = np.median([r[fl] for r in Lr])
    c = np.median([r[fl] for r in O])
    print('%-12s %10.3f %10.3f %10.3f %9.3f' % (fl, a, b, c, auc([r[fl] for r in H], [r[fl] for r in O])))
