# -*- coding: utf-8 -*-
"""阶段 F：物理特征评估 + 排序，检验哪些特征能分出击球。"""
import json
import numpy as np
import vp_evt as E
import vp_phys as PH

SR = 48000
rows = json.load(open('sig/ev_lib2.json', encoding='utf-8'))
x, sr = E.read_wav('sig/clean48_175s.wav')

FEATS = ['kurt', 'crest', 'zcr', 'hf_rise', 'hf_decay', 'hf_sustain',
         'low_ratio', 'flat', 'centroid']

for r in rows:
    f = PH.impact_features(x, sr, r['t'])
    if f:
        r.update(f)

json.dump(rows, open('sig/ev_phys.json', 'w'), ensure_ascii=False)

H = [r for r in rows if r['label'] == 'hit']
L = [r for r in rows if r['label'] == 'land']
O = [r for r in rows if r['label'] == 'other']


def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    return float(((a > b).astype(float) + 0.5 * (a == b)).mean())


print('%-12s %10s %10s %10s %9s' % ('特征', 'hit中位', 'land中位', 'other中位', 'AUC'))
print('-' * 58)
res = []
for f in FEATS:
    a = np.median([r[f] for r in H])
    b = np.median([r[f] for r in L])
    c = np.median([r[f] for r in O])
    v = auc([r[f] for r in H], [r[f] for r in O])
    res.append((f, v))
    print('%-12s %10.3f %10.3f %10.3f %9.3f' % (f, a, b, c, v))

print('\n--- 联合（简单 z 分之和）排名效果 ---')
z = {}
for f in FEATS:
    vals = np.array([r[f] for r in rows])
    mu, sd = vals.mean(), vals.std() + 1e-9
    z[f] = (vals - mu) / sd
for r in rows:
    r['z_flat'] = float(z['flat'][rows.index(r)]) if False else 0.0
# 重新按 index 对齐
idx_of = {id(r): i for i, r in enumerate(rows)}
for f in FEATS:
    vals = np.array([r[f] for r in rows])
    mu, sd = vals.mean(), vals.std() + 1e-9
    for i, r in enumerate(rows):
        r['z_' + f] = float((vals[i] - mu) / sd)

for name, expr in [('flat + kurt', lambda r: r['z_flat'] + r['z_kurt']),
                   ('flat + crest', lambda r: r['z_flat'] + r['z_crest']),
                   ('flat - hf_sustain', lambda r: r['z_flat'] - r['z_hf_sustain']),
                   ('crest - low_ratio', lambda r: r['z_crest'] - r['z_low_ratio'])]:
    sc = np.array([expr(r) for r in rows])
    hi = np.array([sc[i] for i, r in enumerate(rows) if r['label'] == 'hit'])
    oo = np.array([sc[i] for i, r in enumerate(rows) if r['label'] == 'other'])
    v = auc(hi, oo)
    # 找一个阈值看检测率/误报
    best = None
    for thr in np.unique(np.round(sc, 3)):
        rec = float((hi > thr).mean())
        fp = int((oo > thr).sum())
        f1 = 2 * rec / (2 * rec + (1 - rec) + fp / max(len(hi), 1))
        if best is None or f1 > best[0]:
            best = (f1, thr, rec, fp)
    print('  %-20s AUC=%.3f  最优阈值 %.2f: 击球检测率 %.0f%%, 其他误报 %d 个'
          % (name, v, best[1], 100 * best[2], best[3]))
