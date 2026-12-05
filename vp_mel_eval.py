# -*- coding: utf-8 -*-
"""阶段 H：log-mel 谱图匹配评估 + 导出可听样本供用户核对。"""
import json
import wave
import numpy as np
import vp_evt as E
import vp_mel as ML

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
M = ML.spec_matrix(x, sr)
print('log-mel 矩阵', M.shape)

rows = json.load(open('sig/ev_lib2.json', encoding='utf-8'))
segs = {}
for r in rows:
    s = ML.event_spectrogram(M, r['t'], sr)
    if s is not None:
        r['mel'] = s
        segs[r['t']] = s

hit_rows = [r for r in rows if r['label'] == 'hit' and 'mel' in r]
land_rows = [r for r in rows if r['label'] == 'land' and 'mel' in r]
oth_rows = [r for r in rows if r['label'] == 'other' and 'mel' in r]
print('可算谱图：hit %d  land %d  other %d' % (len(hit_rows), len(land_rows), len(oth_rows)))

HITV = np.array([r['mel'].ravel() for r in hit_rows])
LANDV = np.array([r['mel'].ravel() for r in land_rows])
OTHV = np.array([r['mel'].ravel() for r in oth_rows])


def min_d(query, tmpl):
    """query 到模板集合的最小距离（欧氏）。"""
    d2 = ((query[None, :] - tmpl) ** 2).mean(axis=1)
    return float(np.sqrt(d2.min()))


# 留一：用其他 72 个击球当模板，检验每个击球能否被认出
print('\n=== 留一交叉验证：用 72 个击球当模板去认第 73 个 ===')
loo_hit = []
for i, r in enumerate(hit_rows):
    tmpl = np.delete(HITV, i, axis=0)
    loo_hit.append(min_d(HITV[i], tmpl))
loo_hit = np.array(loo_hit)
loo_land = np.array([min_d(v, HITV) for v in LANDV])
loo_oth = np.array([min_d(v, HITV) for v in OTHV])
print('击球自身距离  : 中位 %.3f  p90 %.3f' % (np.median(loo_hit), np.percentile(loo_hit, 90)))
print('落地声距离    : 中位 %.3f  p10 %.3f' % (np.median(loo_land), np.percentile(loo_land, 10)))
print('其他事件距离  : 中位 %.3f  p10 %.3f  p5 %.3f' % (np.median(loo_oth), np.percentile(loo_oth, 10), np.percentile(loo_oth, 5)))
sep = (loo_hit[:, None] - loo_oth[None, :])
auc = float((sep < 0).mean() + 0.5 * (sep == 0).mean())
print('AUC(击球更近) = %.3f' % auc)

print('\n--- 阈值扫描（判据：到击球模板的最小距离 < thr 则判为击球）---')
print('%8s %10s %10s %12s' % ('阈值', '击球检测率', '落地误判', '其他误报'))
best = None
for thr in np.arange(0.05, 1.2, 0.025):
    rec = float((loo_hit < thr).mean())
    fa_l = int((loo_land < thr).sum())
    fa_o = int((loo_oth < thr).sum())
    tot_fp = fa_l + fa_o
    print('%8.3f %9.0f%% %10d %12d' % (thr, 100 * rec, fa_l, fa_o))
    if rec >= 0.99 and tot_fp <= 2:
        best = (thr, rec, tot_fp)
        break
print('满足「检测率≥99% 且误报≤2」的最早阈值: %s' % (best,))

json.dump(dict(hit=[r['t'] for r in hit_rows]), open('sig/mel_check.json', 'w'))
print('\n已完成留一评估')
