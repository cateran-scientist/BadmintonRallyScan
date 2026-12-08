# -*- coding: utf-8 -*-
"""色度指纹定稿评估（人标真值，2026-12-09）

口径（opt1–opt3 选出来的）：
  指纹 = 34 段 × (a,b)，每段「跨帧置信度加权中值」（生产口径不变）
  距离 = **逐维白化欧氏**：d² = Σ_i (Δ_i / σ_i)²，σ_i 由「同人对」的差值估（68 个数）
输出：
  · 阈值表（同人通过率 / 异人拒绝率）
  · 残余混淆清单（谁和谁分不开）
  · 「姓名」层：6 人质心的最近邻准确率 + 混淆矩阵（留一段交叉验证）
  · sig/chroma_idlab_model.json（σ + 推荐阈值 + 口径说明，供以后接入）
"""
import json, math
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'; MIN_SEG = 20
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; MEAN = z['mean']; CNT = z['cnt']; CONF = z['conf']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D = NS * 2
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
bwp = META[:, 6]

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < MIN_SEG: continue   # ★ 20 帧（0.67 s）以下指纹不稳，不进真值集
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]),
                     ks=ks, bw=float(np.median(bwp[ks]))))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs): sx['sid'] = i


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0); Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


FP = np.zeros((len(segs), D), np.float32)
for sx in segs:
    ks = sx['ks']
    V = MEAN[ks].reshape(len(ks), D)
    Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
    Vf = np.where(Wc > 0, V, np.nan)
    cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
    FP[sx['sid']] = wmedian_cols(np.where(Wc > 0, V, cm), Wc)

intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]
inter_all = [(a, b) for a, b in combinations(segs, 2) if a['who'] != b['who']]

# σ 只用前 2:00 的同人对拟合（§30A.1 的纪律），再报全量口径
tune_intra = [(a, b) for (a, b) in intra if max(a['f1'], b['f1']) < 3600]
sig2_tune = (np.stack([FP[a['sid']] - FP[b['sid']] for (a, b) in tune_intra]) ** 2).mean(0) + 1e-6
sig2_all = (np.stack([FP[a['sid']] - FP[b['sid']] for (a, b) in intra]) ** 2).mean(0) + 1e-6


def dist(u, v, s2):
    return float(np.sqrt((((u - v) ** 2) / s2).sum()))


def d_of(pairs, s2):
    return np.array([dist(FP[a['sid']], FP[b['sid']], s2) for (a, b) in pairs])


print('段 %d / 同人对 %d / 异人同场对 %d / 异人任意对 %d'
      % (len(segs), len(intra), len(inter), len(inter_all)))

for tag, s2 in (('σ 只用前2:00', sig2_tune), ('σ 用全部人标', sig2_all)):
    A = d_of(intra, s2); B = d_of(inter, s2); B2 = d_of(inter_all, s2)
    print('\n===== %s =====' % tag)
    print('  同人 n=%d 中位 %.2f p90 %.2f p95 %.2f 最大 %.2f'
          % (len(A), np.median(A), np.percentile(A, 90), np.percentile(A, 95), A.max()))
    print('  异人同场 n=%d 最小 %.2f p5 %.2f 中位 %.2f | 异人任意 最小 %.2f'
          % (len(B), B.min(), np.percentile(B, 5), np.median(B), B2.min()))
    auc = float((B[:, None] > A[None, :]).mean())
    print('  AUC(同场) %.4f  AUC(任意) %.4f' % (auc, float((B2[:, None] > A[None, :]).mean())))
    print('  %-8s %-12s %-12s %-8s' % ('阈值', '同人通过', '异人(同场)误认', '错误率'))
    best = (9, 0)
    for th in np.arange(6, 30, 0.5):
        pa = (A <= th).mean(); pb = (B <= th).mean(); e = (1 - pa + pb) / 2
        if e < best[0]: best = (e, th)
        if abs(th * 2 - round(th * 2)) < 1e-9 and (th * 2) % 2 == 0:
            print('  %-8.1f %-12.1f%% %-12.1f%% %.1f%%' % (th, 100 * pa, 100 * pb, 100 * e))
    print('  ★ 等错误点：阈值 %.1f°，同人通过 %.1f%%，异人误认 %.1f%%（各 %.1f%%）'
          % (best[1], 100 * (A <= best[1]).mean(), 100 * (B <= best[1]).mean(), 100 * best[0]))

s2 = sig2_all
A = d_of(intra, s2); B = d_of(inter, s2)
# 残余混淆
print('\n===== 残余混淆：异人同场却比「同人 p90」还近的对 =====')
th90 = float(np.percentile(A, 90))
rows = sorted([(dist(FP[a['sid']], FP[b['sid']], s2), a, b) for (a, b) in inter])[:6]
for (v, a, b) in rows:
    ov = min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1
    print('  %5.2f  #%d(%s %d–%d 框宽%.0f) vs #%d(%s %d–%d 框宽%.0f) 共存%d帧 %s'
          % (v, a['tid'], HN[a['who']], a['f0'], a['f1'], a['bw'],
             b['tid'], HN[b['who']], b['f0'], b['f1'], b['bw'], ov, '↓低于同人p90' if v < th90 else ''))
print('\n===== 最不像的 6 对「同人」 =====')
rows = sorted([(dist(FP[a['sid']], FP[b['sid']], s2), a, b) for (a, b) in intra], reverse=True)[:6]
for (v, a, b) in rows:
    print('  %5.2f  #%d(%s %d–%d 框宽%.0f) vs #%d(%s %d–%d 框宽%.0f) 相隔 %.0f s'
          % (v, a['tid'], HN[a['who']], a['f0'], a['f1'], a['bw'],
             b['tid'], HN[b['who']], b['f0'], b['f1'], b['bw'],
             max(0, max(a['f0'], b['f0']) - min(a['f1'], b['f1'])) / 30.0))

# ---------------- 「姓名」层：留一段的最近质心 ----------------
print('\n===== 「姓名」层：6 人质心的最近邻（留一段交叉验证）=====')
whos = sorted(set(s['who'] for s in segs))
hit = 0; tot = 0
conf = {w: {v: 0 for v in whos} for w in whos}
for sx in segs:
    cents = {}
    for w in whos:
        sel = [s for s in segs if s['who'] == w and s['sid'] != sx['sid']]
        if not sel: continue          # 只有一段的人没法留一，跳过（见输出）
        cents[w] = np.median(np.stack([FP[s['sid']] for s in sel]), axis=0)
    if sx['who'] not in cents:
        continue
    ds = {w: dist(FP[sx['sid']], c, s2) for w, c in cents.items()}
    pred = min(ds, key=ds.get)
    conf[sx['who']][pred] += 1
    tot += 1; hit += (pred == sx['who'])
print('  留一段最近质心准确率 %d/%d = %.1f%%' % (hit, tot, 100.0 * hit / tot))
print('  %-6s' % '' + ''.join('%8s' % HN[w] for w in whos))
for w in whos:
    print('  %-6s' % HN[w] + ''.join('%8d' % conf[w][v] for v in whos))

# ---------------- 模型落盘 ----------------
inv = (1.0 / s2).astype(np.float64)
best_th = None
best_e = 9
for th in np.arange(6, 30, 0.25):
    e = ((A > th).mean() + (B <= th).mean()) / 2
    if e < best_e: best_e, best_th = e, th
out = dict(
    schema=1, variant=VAR, saved='2026-12-09',
    note='34 段 (a,b) 指纹；段内跨帧置信度加权中值；逐维白化欧氏距离；σ 由人标同人对估',
    names_segments=NAMES,
    sigma=[float(x) for x in np.sqrt(s2)],
    weight=[float(x) for x in inv],
    threshold=float(best_th),
    eer=float(best_e),
    stats=dict(intra_n=len(A), intra_p50=float(np.median(A)), intra_p95=float(np.percentile(A, 95)),
               intra_max=float(A.max()), inter_n=len(B), inter_min=float(B.min()),
               inter_p5=float(np.percentile(B, 5)), auc=float((B[:, None] > A[None, :]).mean())),
    labels=dict(names=HN, assign={str(k): v for k, v in LB['assign'].items()}),
)
(ROOT / 'sig' / 'chroma_idlab_model.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print('\n已写 sig/chroma_idlab_model.json（σ 68 个、推荐阈值 %.2f°、EER %.1f%%）'
      % (out['threshold'], 100 * out['eer']))
