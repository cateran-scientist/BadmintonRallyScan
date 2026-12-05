# -*- coding: utf-8 -*-
"""干净段声纹分析 v3：分类器 + 阈值扫描。

判据（用户的验收口径）：
  检测率 = 38 拍里有多少拍附近(±0.35s)至少留下 1 个事件
  误报 = 保留下来的事件里，有多少远离所有击球(>0.35s)
  目标：检测率 38/38 (>99%)，误报 0 (<1%)
"""
import numpy as np

F = np.load('sig/clean_feats.npy')
T = np.load('sig/clean_ev_t.npy')
pos = np.load('sig/clean_pos.npy')
pos_serve = np.load('sig/clean_pos_serve.npy')

import json
st = json.load(open('app_state.json', encoding='utf-8'))
ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
H = np.array(sorted(float(h) for h in ent['hits']))
R = [(float(a), float(b)) for a, b in ent['manual']]
firsts = set()
for a, b in R:
    c = [h for h in H if a - 0.3 <= h <= b + 0.3]
    if c:
        firsts.add(round(min(c), 3))
eval_set = np.array([h for h in H if h <= 170.0 and round(h, 3) not in firsts])
serve_set = np.array([h for h in H if h <= 170.0 and round(h, 3) in firsts])

names = ['snr', 'rise', 'fall', 'dur', 'centroid', 'flat', 'slope', 'lohi', 'hfr'] + \
        ['b%d' % i for i in range(24)]

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

y = (pos | pos_serve).astype(int)
print('样本 %d（正 %d / 负 %d）' % (len(y), y.sum(), (1 - y).sum()))

# ---- 单特征 AUC ----
def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return 0.5
    allv = np.concatenate([p, n])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    rp = ranks[:len(p)].sum()
    return (rp - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


print('\n== 单特征 AUC（>0.7 才算有区分度）==')
aucs = []
for i, nm in enumerate(names):
    a = auc(F[y == 1, i], F[y == 0, i])
    aucs.append((abs(a - 0.5), nm, a))
for _, nm, a in sorted(aucs, reverse=True)[:14]:
    print('  %-10s AUC %.3f' % (nm, a))

# ---- 模型 ----
skf = StratifiedKFold(5, shuffle=True, random_state=0)
for model_name, mk in (('逻辑回归', lambda: LogisticRegression(max_iter=4000, C=1.0)),
                       ('随机森林', lambda: RandomForestClassifier(n_estimators=300, random_state=0, min_samples_leaf=3))):
    oof = np.zeros(len(y))
    for tr, te in skf.split(F, y):
        m = mk()
        m.fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
    a = auc(oof[y == 1], oof[y == 0])
    print('\n== %s：5折 OOF AUC %.3f ==' % (model_name, a))
    print('%6s %6s %8s %8s %8s' % ('阈值', '保留', '检测率拍', '误报', '误报率'))
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        keep = oof >= thr
        if not keep.any():
            continue
        cov = sum(1 for h in eval_set if np.any(np.abs(T[keep] - h) <= 0.35))
        fp = sum(1 for i in np.flatnonzero(keep) if np.min(np.abs(T - eval_set)) > 0.35
                 and np.min(np.abs(T - serve_set)) > 0.35)
        print('%6.2f %6d %6d/%d %8d %7.1f%%'
              % (thr, keep.sum(), cov, len(eval_set), fp, 100 * fp / max(1, keep.sum())))
    np.save('sig/clean_oof_%s.npy' % model_name, oof)

# ---- 未被候选池覆盖的拍 ----
print('\n== 候选池都没覆盖到的评估拍 ==')
for h in eval_set:
    d = np.abs(T - h)
    if d.min() > 0.35:
        print('  拍 %.2f 最近事件在 %+.2fs' % (h, T[np.argmin(d)] - h))
