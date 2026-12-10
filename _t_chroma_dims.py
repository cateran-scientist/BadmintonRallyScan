# -*- coding: utf-8 -*-
"""为什么「剔除/门限」反而变差：数一数每种策略下段指纹实际用了多少维。"""
import numpy as np
from pathlib import Path

ROOT = Path('P:/tracknet')
z = np.load(ROOT / 'sig' / 'chroma_mask3_ylp640_256.npz')
META, CONF, BWD, CBG, NEFF = z['meta'], z['conf'], z['bw'], z['cbg'], z['neff']
ids = META[:, 1].astype(int); fidx = META[:, 0].astype(int)
order = np.lexsort((fidx, ids))
seg_of = np.zeros(len(ids), np.int32)
segs = []
cur = -1; prev_id = None; prev_f = None
for k in order:
    i = int(ids[k]); f = int(fidx[k])
    if i != prev_id or prev_f is None or f - prev_f > 30:
        cur += 1; segs.append([cur, i, f, f, 1])
    else:
        segs[cur][3] = f; segs[cur][4] += 1
    seg_of[k] = cur
    prev_id = i; prev_f = f

NS = CONF.shape[1]
BG_THR, NEFF_FULL, BW_FAR, BW_FAR_W = 10.0, 20, 60.0, 0.3


def dims(W):
    out = []
    for s in segs:
        ks = np.where(seg_of == s[0])[0]
        if len(ks) < 3:
            continue
        out.append(int((W[ks].sum(axis=0) > 0).sum()))
    return np.array(out)


W0 = CONF.copy()
W1 = W0 * np.where(BWD < BW_FAR, BW_FAR_W, 1.0)
W2 = W0 * (CBG >= BG_THR)
W4 = W2 * (NEFF >= NEFF_FULL)
print('总维度 %d' % NS)
for nm, W in (('S0 现行', W0), ('S1 +框宽门', W1), ('S2 +背景段门', W2), ('S4 +像素门', W4)):
    d = dims(W.astype(np.float32))
    print('%-14s 每段可用维度 中位 %2d  最少 %2d  低于 30 维的段 %d/%d'
          % (nm, int(np.median(d)), int(d.min()), int((d < 30).sum()), len(d)))
