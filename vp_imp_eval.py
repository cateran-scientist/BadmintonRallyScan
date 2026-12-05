# -*- coding: utf-8 -*-
"""阶段 J：频谱流起音 + 冲击特征评估。"""
import json
import numpy as np
import vp_evt as E
import vp_imp as IM

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
HITS = np.array(sorted(float(v) for v in d['hits']))
LAND = np.array(sorted(float(v) for v in d['landings']))
HITS = HITS[HITS < CLEAN_END]
LAND = LAND[LAND < CLEAN_END]

x, sr = E.read_wav('sig/clean48_175s.wav')
L, hop = IM.logmel(x, sr)
print('logmel', L.shape)
flux = IM.spectral_flux(L)
peaks, s = IM.peak_pick(flux, hop, sr, k=1.6, bg_ms=260, min_gap_ms=70)
t_peaks = (peaks * HOP + NFFT / 2) / SR if False else (peaks * hop + IM.NFFT / 2) / sr
print('频谱流起音 %d 个' % len(peaks))

cov = np.array([np.min(np.abs(t_peaks - h)) for h in HITS])
print('人标击球 ±0.03s 内有起音: %d/%d' % (int((cov <= 0.03).sum()), len(HITS)))
print('  ±0.05s: %d   ±0.10s: %d   ±0.15s: %d'
      % (int((cov <= 0.05).sum()), int((cov <= 0.10).sum()), int((cov <= 0.15).sum())))
print('  最差 8 个: %s' % np.sort(cov)[-8:].round(3))
covl = np.array([np.min(np.abs(t_peaks - l)) for l in LAND])
print('落地 ±0.05s 内有起音: %d/%d' % (int((covl <= 0.05).sum()), len(LAND)))

rows = []
for t in t_peaks:
    f = IM.impulse_features(x, sr, t)
    if f:
        r = dict(t=float(t), **f)
        dh = float(np.min(np.abs(HITS - t))) if len(HITS) else 9e9
        dl = float(np.min(np.abs(LAND - t))) if len(LAND) else 9e9
        r['dh'] = dh
        r['dl'] = dl
        r['label'] = 'hit' if (dh <= 0.08 and dh <= dl) else ('land' if dl <= 0.08 else 'other')
        rows.append(r)

from collections import Counter
print('\n起音事件标注:', Counter(r['label'] for r in rows))
json.dump(rows, open('sig/imp_rows.json', 'w'), ensure_ascii=False)

H = [r for r in rows if r['label'] == 'hit']
Lr = [r for r in rows if r['label'] == 'land']
O = [r for r in rows if r['label'] == 'other']


def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    return float(((a > b).astype(float) + 0.5 * (a == b)).mean())


FIELDS = ['imp_ratio', 'imp_ratio_hf', 'low_frac', 'low_frac_all', 'flat_head',
          'centroid_head', 'hf_head', 'attack_ms', 'decay_ms', 'dur_ms', 'peak_db']
print('\n%-16s %10s %10s %10s %9s' % ('特征', 'hit中位', 'land中位', 'other中位', 'AUC'))
print('-' * 60)
for f in FIELDS:
    a = np.median([r[f] for r in H])
    b = np.median([r[f] for r in Lr])
    c = np.median([r[f] for r in O])
    print('%-16s %10.3f %10.3f %10.3f %9.3f' % (f, a, b, c, auc([r[f] for r in H], [r[f] for r in O])))
