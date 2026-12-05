# -*- coding: utf-8 -*-
"""阶段 G：用冲击判据评估 + 用「用户给的干净段」构造真正的评估集。

同时：把「其他」事件按是否接近击球/落地重新分层，避免人声稀释信号。
"""
import json
import numpy as np
import vp_evt as E
import vp_phys2 as P2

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
rows = json.load(open('sig/ev_lib2.json', encoding='utf-8'))

M, hop, ef = P2.band_matrix(x, sr)
print('频带矩阵', M.shape, 'hop %.1fms' % (hop / sr * 1000))

for r in rows:
    s = P2.impact_scores(M, hop, sr, r['t'])
    if s:
        r.update(s)

json.dump(rows, open('sig/ev_phys2.json', 'w'), ensure_ascii=False)

H = [r for r in rows if r['label'] == 'hit']
L = [r for r in rows if r['label'] == 'land']
O = [r for r in rows if r['label'] == 'other']
T = np.array([r['t'] for r in rows])


def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    return float(((a > b).astype(float) + 0.5 * (a == b)).mean())


FIELDS = ['broadband', 'multiband', 'best_multiband', 'rise_ms', 'max_slope',
          'hf_share', 'dmax', 'dmean', 'd_median', 'low_max', 'mid_max',
          'high_max', 'n_band6', 'n_band3']
print('\n%-16s %10s %10s %10s %9s' % ('特征', 'hit中位', 'land中位', 'other中位', 'AUC'))
print('-' * 60)
for f in FIELDS:
    a = np.median([r[f] for r in H])
    b = np.median([r[f] for r in L])
    c = np.median([r[f] for r in O])
    print('%-16s %10.3f %10.3f %10.3f %9.3f' % (f, a, b, c, auc([r[f] for r in H], [r[f] for r in O])))

# ---- 关键：把 other 分层。离任何击球/落地都远的 = 纯干扰（很可能是球鞋/人声）----
hit_t = T[[i for i, r in enumerate(rows) if r['label'] == 'hit']]
land_t = T[[i for i, r in enumerate(rows) if r['label'] == 'land']]
far = []
for i, r in enumerate(rows):
    if r['label'] != 'other':
        continue
    d1 = np.min(np.abs(hit_t - r['t'])) if len(hit_t) else 9e9
    d2 = np.min(np.abs(land_t - r['t'])) if len(land_t) else 9e9
    r['d_hit'] = float(d1)
    r['d_land'] = float(d2)
    if d1 > 1.2 and d2 > 1.2:
        far.append(r)
print('\n离击球/落地 >1.2s 的「纯干扰」事件: %d 个' % len(far))
for f in FIELDS:
    print('  %-16s AUC(hit vs 纯干扰)=%.3f   hit中位=%.2f  干扰中位=%.2f'
          % (f, auc([r[f] for r in H], [r[f] for r in far]),
             np.median([r[f] for r in H]), np.median([r[f] for r in far])))
json.dump(rows, open('sig/ev_phys2.json', 'w'), ensure_ascii=False)
