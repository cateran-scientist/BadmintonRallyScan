# -*- coding: utf-8 -*-
"""阶段 O：48kHz 波形级锐度特征评估。"""
import json
import numpy as np
import vp_evt as E
import vp_imp as IM
import vp_env2 as EN

SR = 48000
rows = json.load(open('sig/short_rows.json', encoding='utf-8'))
x, sr = E.read_wav('sig/clean48_175s.wav')

print('算 48k 带通包络...')
bp_hf = EN.bandpass(x, sr, 1800, 8000)
bp_lf = EN.bandpass(x, sr, 150, 1200)
env_hf, hop = EN.fast_env(bp_hf)
env_lf, _ = EN.fast_env(bp_lf)
print('包络长度', len(env_hf))

for r in rows:
    a = EN.sharp_features(bp_hf, sr, r['t'], env_hf, hop)
    b = EN.sharp_features(bp_lf, sr, r['t'], env_lf, hop)
    if a and b:
        r.update(a)
        r['lf_rise_10_90'] = b['rise_10_90']
        r['lf_max_slope'] = b['max_slope']
        r['lf_decay30'] = b['decay30']
        r['hf_lf_rise'] = a['rise_10_90'] / max(b['rise_10_90'], 1e-6)
        r['hf_lf_slope'] = a['max_slope'] / max(b['max_slope'], 1e-6)

rows = [r for r in rows if 'rise_10_90' in r]
json.dump(rows, open('sig/sharp_rows.json', 'w'), ensure_ascii=False)

H = [r for r in rows if r['label'] == 'hit']
L = [r for r in rows if r['label'] == 'land']
O = [r for r in rows if r['label'] == 'other']


def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    return float(((a > b).astype(float) + 0.5 * (a == b)).mean())


FIELDS = ['rise_10_90', 'rise_20_80', 'fall_90_10', 'max_slope', 'mean_slope',
          'decay30', 'env_pk', 'env_ratio',
          'lf_rise_10_90', 'lf_max_slope', 'lf_decay30', 'hf_lf_rise', 'hf_lf_slope']
print('\n%-16s %10s %10s %10s %9s' % ('特征', 'hit中位', 'land中位', 'other中位', 'AUC'))
print('-' * 60)
for f in FIELDS:
    a = np.median([r[f] for r in H])
    b = np.median([r[f] for r in L])
    c = np.median([r[f] for r in O])
    print('%-16s %10.3f %10.3f %10.3f %9.3f' % (f, a, b, c, auc([r[f] for r in H], [r[f] for r in O])))

print('\n--- 击球事件里上升沿的分布（看是否真的在 1~3ms）---')
rr = np.array([r['rise_10_90'] for r in H])
print('  p5 %.2f  p25 %.2f  中位 %.2f  p75 %.2f  p95 %.2f ms'
      % (np.percentile(rr, 5), np.percentile(rr, 25), np.median(rr),
         np.percentile(rr, 75), np.percentile(rr, 95)))
ro = np.array([r['rise_10_90'] for r in O])
print('  other: p5 %.2f  中位 %.2f  p95 %.2f ms'
      % (np.percentile(ro, 5), np.median(ro), np.percentile(ro, 95)))
