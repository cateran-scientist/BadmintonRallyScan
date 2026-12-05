# -*- coding: utf-8 -*-
"""阶段 D：73 个真击球 vs 1519 个其他事件 —— 哪些物理特征能分开。"""
import json
import numpy as np

rows = json.load(open('sig/ev_lib2.json', encoding='utf-8'))
H = [r for r in rows if r['label'] == 'hit']
L = [r for r in rows if r['label'] == 'land']
O = [r for r in rows if r['label'] == 'other']

FIELDS = ['attack_ms', 'fall_ms', 'dur_ms', 'env_snr', 'sharp', 'env_pk',
          'low', 'mid', 'high', 'vhi', 'centroid', 'flat', 'pk_band']


def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    r = (a > b).astype(float) + 0.5 * (a == b)
    return float(r.mean())


print('%-12s %10s %10s %10s %8s' % ('特征', 'hit中位', 'land中位', 'other中位', 'AUC(hit/other)'))
print('-' * 60)
for f in FIELDS:
    a = np.median([r[f] for r in H])
    b = np.median([r[f] for r in L])
    c = np.median([r[f] for r in O])
    v = auc([r[f] for r in H], [r[f] for r in O])
    print('%-12s %10.3f %10.3f %10.3f %8.3f' % (f, a, b, c, v))

print('\n--- 每个 hit 事件在 other 中的排名（1=最强）---')
print('特征按 AUC 排序，各 hit 事件的百分位排名（<5% 意味着进了前 5%）')
res = {}
for f in FIELDS:
    vals = np.array([r[f] for r in O])
    hv = np.array([r[f] for r in H])
    # 对每个 hit，算它在 other 里的百分位（双侧取小）
    pct = []
    for v in hv:
        below = (vals < v).mean()
        above = (vals > v).mean()
        pct.append(min(below, above))
    pct = np.array(pct)
    res[f] = (auc(hv, vals), pct)
for f, (v, pct) in sorted(res.items(), key=lambda kv: -abs(kv[1][0] - 0.5)):
    print('  %-12s AUC=%.3f  中位百分位=%.1f%%  进入前5%%的hit数=%d/%d'
          % (f, v, 100 * np.median(pct), int((pct < 0.05).sum()), len(H)))
