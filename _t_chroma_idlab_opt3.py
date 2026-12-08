# -*- coding: utf-8 -*-
"""色度指纹优化 3 · 聚合权重 / 背景扣除强度 / 段子集（人标真值，5 折 CV）

在 opt2 定下的「逐维白化欧氏」上，只改三件事（都不动掩膜几何）：
  ① 跨帧聚合权重：conf / conf×纯净度 f6 / conf×f6 且剔 f6<0.35 的帧
  ② 段指纹里扣掉「本地背景环」的比例 λ（0 = 不扣，1 = 全扣）
  ③ 只用部分段（去腿脚 / 只用躯干+头+上臂）
评估一律 5 折（按段分折，Σ 只用其他折拟合）。
"""
import json, math
from itertools import combinations
from pathlib import Path
import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; MEAN = z['mean']; F6 = z['f6']; CNT = z['cnt']; CONF = z['conf']; BG = z['bg']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D = NS * 2
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < 12: continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs): sx['sid'] = i
NF = 5
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter_co = [(a, b) for a, b in combinations(segs, 2)
            if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0); Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


def build_fp(wmode='conf', lam=0.0, keep=None, cap=200):
    FP = np.zeros((len(segs), D), np.float32)
    for sx in segs:
        ks = sx['ks']
        if len(ks) > cap: ks = ks[np.linspace(0, len(ks) - 1, cap).astype(int)]
        V = MEAN[ks].reshape(len(ks), D).copy()
        if lam > 0:
            bg = BG[ks]
            bgr = np.zeros((len(ks), D), np.float32)
            bgr[:, 0::2] = bg[:, 0:1]; bgr[:, 1::2] = bg[:, 1:2]
            V = V - lam * bgr
        w = np.where(CONF[ks] > 0, CONF[ks], 0.0).astype(np.float32)
        if wmode == 'conff6':
            w = w * (0.3 + F6[ks])
        elif wmode == 'f6floor':
            ok = F6[ks] >= 0.35
            w = np.where(ok, w, 0.0)
        Wc = w.repeat(2, 1)
        Vf = np.where(Wc > 0, V, np.nan)
        cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
        fp = wmedian_cols(np.where(Wc > 0, V, cm), Wc)
        if keep is not None:
            fp = fp.reshape(NS, 2) * keep[:, None]
            fp = fp.reshape(-1)
        FP[sx['sid']] = fp
    return FP


def auc_er(A, B):
    A = np.asarray(A); B = np.asarray(B)
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    if len(A) < 3 or len(B) < 3: return None
    auc = float((B[:, None] > A[None, :]).mean() + 0.5 * (B[:, None] == A[None, :]).mean())
    vs = np.unique(np.concatenate([A, B])); ths = (vs[:-1] + vs[1:]) / 2
    if len(ths) > 800: ths = ths[np.linspace(0, len(ths) - 1, 800).astype(int)]
    err = np.array([(A > t).mean() + (B < t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return dict(auc=auc, eer=100 * float(err[k]), th=float(ths[k]), nA=len(A), nB=len(B),
                a50=float(np.median(A)), a95=float(np.percentile(A, 95)), amax=float(A.max()),
                bmin=float(B.min()), b05=float(np.percentile(B, 5)))


def cv_diag(FP, tag):
    allA, allB = [], []
    aucs = []
    for k in range(NF):
        tr = [FP[a['sid']] - FP[b['sid']] for (a, b) in intra if fold[a['sid']] != k and fold[b['sid']] != k]
        S = np.stack(tr)
        sig2 = (S ** 2).mean(0) + 1e-6
        w = 1.0 / sig2
        A = [float(np.sqrt((((FP[a['sid']] - FP[b['sid']]) ** 2) * w).sum()))
             for (a, b) in intra if fold[a['sid']] == k and fold[b['sid']] == k]
        B = [float(np.sqrt((((FP[a['sid']] - FP[b['sid']]) ** 2) * w).sum()))
             for (a, b) in inter_co if fold[a['sid']] == k and fold[b['sid']] == k]
        r = auc_er(A, B)
        if r: aucs.append(r['auc'])
        allA += A; allB += B
    pooled = auc_er(allA, allB)
    print('  %-30s 5折 AUC %s | 合并 AUC %.3f EER %5.1f%% | 同人p95 %6.2f 最大 %6.2f | 异人最小 %6.2f'
          % (tag, ' '.join('%.3f' % x for x in aucs), pooled['auc'], pooled['eer'],
             pooled['a95'], pooled['amax'], pooled['bmin']))
    return pooled


print('段 %d 同人 %d 异人同场 %d' % (len(segs), len(intra), len(inter_co)))
print('\n===== ① 聚合权重 =====')
for wm in ('conf', 'conff6', 'f6floor'):
    cv_diag(build_fp(wmode=wm), '权重=%s' % wm)
print('\n===== ② 本地背景扣除 λ =====')
for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
    cv_diag(build_fp(wmode='conf', lam=lam), 'λ=%.2f' % lam)
print('\n===== ③ 段子集 =====')
keep_all = np.ones(NS, np.float32)
keep_no_leg = np.ones(NS, np.float32)
for j, nm in enumerate(NAMES):
    if nm.startswith(('shin', 'foot')):
        keep_no_leg[j] = 0
keep_torso = np.zeros(NS, np.float32)
for j, nm in enumerate(NAMES):
    if nm.startswith(('torso', 'head', 'uarm')):
        keep_torso[j] = 1
keep_upper = np.zeros(NS, np.float32)
for j, nm in enumerate(NAMES):
    if nm.startswith(('torso', 'head', 'uarm', 'farm')):
        keep_upper[j] = 1
for keep, tag in ((keep_all, '全部 34 段'), (keep_no_leg, '去小腿+脚（26 段）'),
                  (keep_torso, '躯干+头+上臂（14 段）'), (keep_upper, '躯干+头+全臂（20 段）')):
    cv_diag(build_fp(wmode='conf', keep=keep), tag)
