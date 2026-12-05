# -*- coding: utf-8 -*-
"""用画面网格的空间集中度区分「挥拍击球」与「走动/摩擦」。

击球：手部所在的少数网格单元突然动 → 峰值高、空间集中
走动/摩擦：多个相邻单元小幅动 → 峰值低、分散
"""
import json

import numpy as np

d = np.load('sig/scene.npz')
G = d['grids']                      # (2397,9,16)
NEAR = d['near']
FPS = float(d['fps'])
nfr = len(G)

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

T = np.load('sig/c5_ev_t.npy')
F = np.load('sig/c5_feats.npy')
loo = np.load('sig/c9_loo.npy')
NAMES = ['snr', 'rise', 'fall', 'dur', 'punch', 'pre_q', 'ring', 'centroid', 'slope', 'lohi', 'hfr',
         'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bstd'] + ['b%d' % i for i in range(24)]


def swing(t, half=3, ring=20):
    k = int(round(t * FPS))
    if k < half + 2 or k >= nfr - half - 2:
        return 0.0, 0.0, 0.0
    w = G[k - half:k + half + 1].reshape(-1, 144).max(0)          # 每单元窗口内峰值
    base = G[max(0, k - ring):max(0, k - half)].reshape(-1, 144).max(0)
    base2 = G[min(nfr, k + half + 1):min(nfr, k + ring)].reshape(-1, 144).max(0)
    b = np.maximum(base, base2)
    prom = np.maximum(w - b, 0)
    peak = float(prom.max())
    conc = float(prom.max() / max(prom.sum(), 1e-9))              # 空间集中度
    ncell = int((prom > 0.4 * peak).sum())
    return peak, conc, ncell


print('== 人标击球（38 拍 + 7 发球）==')
pm = np.array([swing(t) for t in eval_set])
ps = np.array([swing(t) for t in serve_set])
print('38 拍 : peak 中位 %.4f  集中度中位 %.3f  活跃单元中位 %.0f'
      % (np.median(pm[:, 0]), np.median(pm[:, 1]), np.median(pm[:, 2])))
print('  发球: peak 中位 %.4f  集中度中位 %.3f' % (np.median(ps[:, 0]), np.median(ps[:, 1])))

far = np.array([min(np.min(np.abs(eval_set - t)), np.min(np.abs(serve_set - t))) > 0.35 for t in T])
swing_all = np.array([swing(t) for t in T])

print('\n== 「远拍」事件按画面集中度分组 ==')
print('%-12s %8s %8s %8s %8s %8s %8s' % ('event', 'peak', '集中度', '单元数', '分数', 'bhi', 'punch'))
strong = np.flatnonzero(far & (F[:, NAMES.index('snr')] > 6))
strong = sorted(strong, key=lambda i: -F[i, NAMES.index('snr')])[:20]
for i in strong:
    print('%-12.2f %8.4f %8.3f %8.0f %8.2f %8.1f %8.0f'
          % (T[i], swing_all[i, 0], swing_all[i, 1], swing_all[i, 2], loo[i],
             F[i, NAMES.index('bhi')], F[i, NAMES.index('punch')]))

print('\n== 画面集中度能否区分 真击球 vs 强非击球？==')
hit_mask = np.zeros(len(T), bool)
for h in list(eval_set) + list(serve_set):
    hit_mask |= np.abs(T - h) <= 0.35
pk_hit = swing_all[hit_mask, 0]
pk_far = swing_all[far, 0]
print('击球附近事件 peak 中位 %.4f p25 %.4f' % (np.median(pk_hit), np.percentile(pk_hit, 25)))
print('远拍事件     peak 中位 %.4f p75 %.4f' % (np.median(pk_far), np.percentile(pk_far, 75)))
for thr in (0.05, 0.1, 0.15, 0.2, 0.3):
    a = (pk_hit > thr).mean()
    b = (pk_far > thr).mean()
    print('  peak>%.2f : 击球侧 %.0f%%   远拍侧 %.0f%%' % (thr, 100 * a, 100 * b))
