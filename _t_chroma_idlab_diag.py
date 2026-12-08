# -*- coding: utf-8 -*-
"""诊断：同人角为什么大？逐段剖面 + 框大小 + 段纯净度（只读缓存）"""
import json, math
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; MEAN = z['mean']; CNT = z['cnt']; CONF = z['conf']; F6 = z['f6']
NAMES = [str(x) for x in z['names']]
NS = len(NAMES)
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
bw = META[:, 6]; bh = META[:, 7]
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = LB['names']

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

def wmedian_cols(V, W):
    o = np.argsort(V, axis=0); Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]

SEGS = {}
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < 12: continue
    V = MEAN[ks].reshape(len(ks), NS * 2).copy()
    W = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
    fp = wmedian_cols(V, W).reshape(NS, 2)
    SEGS[(t, s)] = dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]),
                        n=len(ks), fp=fp, bw=float(np.median(bw[ks])), bh=float(np.median(bh[ks])),
                        cnt=CNT[ks].mean(0), f6=F6[ks].mean(0), ks=ks)

def ang(u, v):
    a = u.ravel(); b = v.ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return math.degrees(math.acos(max(-1, min(1, float(a @ b) / (na * nb)))))

print('段 %d 个' % len(SEGS))
print('\n=== 每段基本信息（按 who 分组）===')
for kk, S in sorted(SEGS.items(), key=lambda kv: (kv[1]['who'], kv[1]['f0'])):
    print('  #%-2d who=%-4s %4d–%4d n=%4d 框宽%5.1f 高%5.1f  段纯净度f6均%.2f 像素均%5.0f'
          % (S['tid'], HN[S['who']], S['f0'], S['f1'], S['n'], S['bw'], S['bh'], S['f6'].mean(), S['cnt'].mean()))

# 最难的几对：逐段剖面
pairs = [(62.3, (28, 0), (43, 0)), (58.1, (11, 0), (27, 1)), (53.4, (31, 0), (32, 0)),
         (52.2, (2, 0), (6, 1)), (37.7, (1, 0), (3, 0)), (38.8, (19, 17), (21, 2))]
print('\n=== 逐段剖面（角度 / 两段 (a,b) ）===')
for tag, pa, pb in pairs:
    A = SEGS.get(pa); B = SEGS.get(pb)
    if A is None or B is None:
        print('  缺段', pa, pb); continue
    print('  --- %.1f°  #%d(%s %d–%d, 框宽%.0f) vs #%d(%s %d–%d, 框宽%.0f)'
          % (tag, A['tid'], HN[A['who']], A['f0'], A['f1'], A['bw'],
             B['tid'], HN[B['who']], B['f0'], B['f1'], B['bw']))
    d = []
    for j in range(NS):
        u, v = A['fp'][j], B['fp'][j]
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-6 or nv < 1e-6:
            continue
        c = float(u @ v) / (nu * nv)
        d.append((math.degrees(math.acos(max(-1, min(1, c)))), NAMES[j], u, v, nu, nv))
    d.sort(reverse=True)
    for (a, nm, u, v, nu, nv) in d[:6]:
        print('      %-8s %5.1f°   A=(%6.1f,%6.1f) |%5.1f|   B=(%6.1f,%6.1f) |%5.1f|'
              % (nm, a, u[0], u[1], nu, v[0], v[1], nv))

print('\n=== 全局偏移 vs 逐段差异 ===')
for tag, pa, pb in pairs:
    A = SEGS.get(pa); B = SEGS.get(pb)
    if A is None or B is None: continue
    d = A['fp'] - B['fp']
    m = d.mean(0)
    res = []
    for j in range(NS):
        u, v = A['fp'][j] - m, B['fp'][j] - m
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-6 or nv < 1e-6:
            continue
        res.append(math.degrees(math.acos(max(-1, min(1, float(u @ v) / (nu * nv))))))
    print('  %.1f°  平均偏移(%.1f,%.1f)  去掉平均偏移后各段残差中位 %.1f°'
          % (tag, m[0], m[1], float(np.median(res))))
