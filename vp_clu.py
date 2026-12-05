# -*- coding: utf-8 -*-
"""阶段 I：干扰事件聚类 + 逐簇谱图渲染。

目的：搞清楚「非击球事件」到底分几类，哪一簇是球鞋声。
"""
import json
import numpy as np
import vp_evt as E
import vp_mel as ML
import vp_plot2 as P

SR = 48000
rows = json.load(open('sig/ev_phys2.json', encoding='utf-8'))
x, sr = E.read_wav('sig/clean48_175s.wav')
M = ML.spec_matrix(x, sr)

T = np.array([r['t'] for r in rows])
hit_t = T[[i for i, r in enumerate(rows) if r['label'] == 'hit']]
land_t = T[[i for i, r in enumerate(rows) if r['label'] == 'land']]

# 纯干扰：离击球/落地都 > 1.2s
pure = []
for r in rows:
    if r['label'] != 'other':
        continue
    if np.min(np.abs(hit_t - r['t'])) <= 1.2:
        continue
    if np.min(np.abs(land_t - r['t'])) <= 1.2:
        continue
    s = ML.event_spectrogram(M, r['t'], sr)
    if s is None:
        continue
    r['melv'] = s.ravel()
    pure.append(r)
print('纯干扰事件 %d 个' % len(pure))

V = np.array([r['melv'] for r in pure])
# k-means（numpy 手写）
K = 8
rng = np.random.default_rng(0)
C = V[rng.choice(len(V), K, replace=False)].copy()
for it in range(40):
    d2 = ((V[:, None, :] - C[None, :, :]) ** 2).sum(axis=2) if len(V) < 400 else None
    if d2 is None:
        # 分块
        lab = np.empty(len(V), int)
        for i in range(0, len(V), 200):
            blk = V[i:i + 200]
            lab[i:i + 200] = ((blk[:, None, :] - C[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    else:
        lab = d2.argmin(axis=1)
    for k in range(K):
        if (lab == k).any():
            C[k] = V[lab == k].mean(axis=0)
print('聚类完成')

info = []
for k in range(K):
    idx = np.flatnonzero(lab == k)
    if not len(idx):
        continue
    # 簇内离中心最近的（最典型的）
    dd = ((V[idx] - C[k]) ** 2).sum(axis=1)
    j = idx[np.argsort(dd)[:6]]
    members = [pure[i] for i in idx]
    info.append(dict(k=k, n=len(idx),
                     high=float(np.median([m['high'] for m in members])),
                     flat=float(np.median([m['flat'] for m in members])),
                     centroid=float(np.median([m['centroid'] for m in members])),
                     dur=float(np.median([m['dur_ms'] for m in members])),
                     rep=[pure[i]['t'] for i in j]))
    print('簇%d n=%4d  高频%.2f 平坦%.3f 质心%6.0f 时长%5.0fms  代表 t=%s'
          % (k, len(idx), info[-1]['high'], info[-1]['flat'], info[-1]['centroid'],
             info[-1]['dur'], [round(t, 2) for t in info[-1]['rep'][:3]]))

json.dump(info, open('sig/clusters.json', 'w'), ensure_ascii=False)
np.save('sig/cluster_labels.npy', lab)
json.dump([r['t'] for r in pure], open('sig/pure_times.json', 'w'))

# 渲染：每簇 2 个代表 + 4 个击球
def seg_of(t, pre=0.02, post=0.13):
    i0 = max(0, int((t - pre) * SR))
    i1 = min(len(x), int((t + post) * SR))
    return x[i0:i1]


items = []
for it in info:
    for t in it['rep'][:2]:
        items.append(('C%d' % it['k'], t))
for r in rows:
    if r['label'] == 'hit':
        items.append(('HIT', r['t']))
items = items[:12] + items[-4:]
W, RH, COLS = 460, 250, 4
nrow = int(np.ceil(len(items) / COLS))
canvas = np.full((RH * nrow, W * COLS, 3), 20, np.uint8)
for idx, (k, t) in enumerate(items):
    s = seg_of(t)
    a = np.abs(s)
    pk = int(np.argmax(a))
    s = s[max(0, pk - 200):pk + 6000]
    if len(s) < 2000:
        continue
    sp = ML.spec_matrix(s, sr)
    tmp = 'sig/_t.png'
    P.render(s, tmp, title='%s t=%.2f' % (k, t), dur=len(s) / SR, width=W)
    import cv2
    im = cv2.imread(tmp)
    im = cv2.resize(im, (W, 250))
    r = idx // COLS
    c = idx % COLS
    canvas[r * RH:r * RH + 250, c * W:(c + 1) * W] = im
cv2.imwrite('sig/cluster_specs.png', canvas)
print('已保存 sig/cluster_specs.png')
