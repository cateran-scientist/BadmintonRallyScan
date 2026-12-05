# -*- coding: utf-8 -*-
"""用画面网格运动量核对：声音事件的时刻，画面上到底有没有人在挥拍。
目的：把「真击球」和「球鞋声/落地声」区分开，从而正确计算误报率。"""
import json

import numpy as np

d = np.load('sig/scene.npz')
G = d['grids']            # (2397, 9, 16) 10fps
FPS = float(d['fps'])
NEAR = d['near']
nfr = len(G)
T_END = 170.0
gmax = G.reshape(nfr, -1).max(1)        # 每帧最强网格单元
gmean = G.reshape(nfr, -1).mean(1)

st = json.load(open('app_state.json', encoding='utf-8'))
ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
H = np.array(sorted(float(h) for h in ent['hits']))
R = [(float(a), float(b)) for a, b in ent['manual']]
firsts = set()
for a, b in R:
    c = [h for h in H if a - 0.3 <= h <= b + 0.3]
    if c:
        firsts.add(round(min(c), 3))
eval_set = np.array([h for h in H if h <= T_END and round(h, 3) not in firsts])
serve_set = np.array([h for h in H if h <= T_END and round(h, 3) in firsts])

F = np.load('sig/c5_feats.npy')
T = np.load('sig/c5_ev_t.npy')
core = np.load('sig/c5_core.npy')
loo = np.load('sig/c5_loo.npy')
NAMES = ['snr', 'rise', 'fall', 'dur', 'punch', 'pre_q', 'ring', 'centroid', 'slope', 'lohi', 'hfr',
         'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bstd'] + ['b%d' % i for i in range(24)]


def motion(t, half=3):
    """事件时刻的局部运动突出度：窗口内最强单元 vs 环带中位"""
    k = int(round(t * FPS))
    if k < 6 or k >= nfr - 6:
        return 0.0, 0.0
    w = slice(max(0, k - half), min(nfr, k + half + 1))
    ring = np.concatenate([gmax[max(0, k - 20):max(0, k - half)],
                           gmax[min(nfr, k + half + 1):min(nfr, k + 20)]])
    base = np.median(ring) if len(ring) else 0.0
    prom = float(gmax[w].max() - base)
    near_prom = float(NEAR[w].max() - (np.median(NEAR[max(0, k - 20):max(0, k - half)]) if k > half else 0))
    return prom, near_prom


print('== 人标击球时刻的画面运动突出度 ==')
pm = np.array([motion(t)[0] for t in eval_set])
pn = np.array([motion(t)[1] for t in eval_set])
print('38 拍：grid 突出度 中位 %.4f  p25 %.4f  min %.4f | near 突出度 中位 %.4f'
      % (np.median(pm), np.percentile(pm, 25), pm.min(), np.median(pn)))
sm = np.array([motion(t)[0] for t in serve_set])
print('  发球 7 拍：grid 突出度 中位 %.4f' % np.median(sm))

fp_idx = np.load('sig/c5_fp_top.npy')
print('\n== 高分"误报"事件的画面运动 ==')
print('%-12s %8s %8s %8s %8s %8s' % ('event', '分数', 'bhi', 'punch', 'grid突', 'near突'))
rows = []
for i in fp_idx:
    g, nn = motion(T[i])
    rows.append((T[i], loo[i], F[i, NAMES.index('bhi')], F[i, NAMES.index('punch')], g, nn))
for t, s, bhi, pu, g, nn in rows:
    print('%-12.2f %8.2f %8.1f %8.0f %8.4f %8.4f' % (t, s, bhi, pu, g, nn))

print('\n== 阈值核对：把 grid 突出度 > X 判为"画面有挥拍" ==')
for thr in (0.005, 0.01, 0.02, 0.03):
    tp = int((pm > thr).sum())
    print('  thr=%.3f: 38 拍中 %d 拍画面有明显动作 (%.0f%%)' % (thr, tp, 100 * tp / len(pm)))
