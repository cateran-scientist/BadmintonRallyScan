# -*- coding: utf-8 -*-
"""色度指纹优化 · 距离度量/权重学习（人标真值，2026-12-09）

诊断结论：整条余弦在「弱色段」上病态 —— 很多段均值只有 (a,b)≈(1,2)，模长 1~5，
方向几乎是噪声，余弦却给它 150° 的「角度」。而两个都接近灰的段，欧氏距离其实很小。
⇒ 本轮主假设：**改用 (a,b) 的欧氏距离 + 按「同人波动」白化**，不再用夹角。

指标族：
  cos         整条 68 维余弦（现行）
  euc         整条 68 维欧氏
  euc_seg     逐段欧氏再平均
  white       逐维白化欧氏（每维权重 1/σ²，σ 由 tune 同人对估）
  white_seg   逐段白化欧氏（每段一个 1/σ²，34 个参数）
  fisher_seg  逐段 Fisher 权重（(μ异−μ同)/(σ同²)，34 个参数，tune 拟合）
调参只用前 2:00，后 0:50 只验。
"""
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet'); VAR = 'ylp640_256'
CACHE = ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR)
TUNE_END = 3600
MIN_SEG_FRAMES = 12
CAP_FRAMES = 200
RNG = np.random.default_rng(11)

z = np.load(CACHE, allow_pickle=True)
META = z['meta']
MEAN, MED, M6, M14 = z['mean'], z['med'], z['m6'], z['m14']
CNT, CONF = z['cnt'], z['conf']
NAMES = [str(x) for x in z['names']]
NS = len(NAMES)
EST = {'mean': MEAN, 'med': MED, 'm6': M6, 'm14': M14}
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = LB['names']

frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < MIN_SEG_FRAMES:
        continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0); Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


def build_fp(est, agg='wmed', cap=CAP_FRAMES):
    """返回 FP (nseg,34,2) 与 PUR (nseg,34) 像素数"""
    A = EST[est]; FP = np.zeros((len(segs), NS, 2), np.float32); PUR = np.zeros((len(segs), NS), np.float32)
    for sx in segs:
        ks = sx['ks']
        if len(ks) > cap:
            ks = ks[np.linspace(0, len(ks) - 1, cap).astype(int)]
        V = A[ks].reshape(len(ks), NS * 2)
        Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
        if agg == 'wmed':
            Vf = np.where(Wc > 0, V, np.nan)
            cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
            out = wmedian_cols(np.where(Wc > 0, V, cm), Wc)
        else:
            Vf = np.where(Wc > 0, V, 0.0)
            s = Wc.sum(0); out = np.where(s > 1e-9, (Vf * Wc).sum(0) / np.maximum(s, 1e-9), 0.0)
        FP[sx['sid']] = out.reshape(NS, 2)
        PUR[sx['sid']] = CNT[ks].mean(0)
    return FP, PUR


def phase_of(a, b):
    hi = max(a['f1'], b['f1']); lo = min(a['f0'], b['f0'])
    return 'tune' if hi < TUNE_END else ('val' if lo >= TUNE_END else 'mid')


intra = [(a, b, phase_of(a, b)) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter_co = []
inter_all = []
for a, b in combinations(segs, 2):
    if a['who'] == b['who']:
        continue
    ov = max(0, min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1)
    inter_all.append((a, b, phase_of(a, b), ov))
    if ov >= 5:
        inter_co.append((a, b, phase_of(a, b), ov))
print('段 %d；同人对 %d；异人同场 %d；异人全场 %d' % (len(segs), len(intra), len(inter_co), len(inter_all)))


def metrics(A, B):
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    q = lambda v, p: float(np.sort(v)[int(min(len(v) - 1, max(0, len(v) * p)))])
    a2 = RNG.choice(A, size=min(2500, len(A)), replace=False)
    b2 = RNG.choice(B, size=min(2500, len(B)), replace=False)
    auc = float((b2[:, None] > a2[None, :]).mean())
    # EER：阈值扫在所有样本值上（O(n log n)）
    vs = np.unique(np.concatenate([a2, b2]))
    ths = (vs[:-1] + vs[1:]) / 2.0
    if len(ths) > 600:
        ths = ths[np.linspace(0, len(ths) - 1, 600).astype(int)]
    errs = np.array([(a2 > t).mean() + (b2 < t).mean() for t in ths]) / 2.0
    k = int(np.argmin(errs))
    return dict(nA=len(A), nB=len(B), a50=q(A, .5), a95=q(A, .95), amax=A.max(),
                bmin=B.min(), b05=q(B, .05), auc=auc, th=float(ths[k]), acc=100 * (1 - errs[k]))


def show(tag, m, unit=''):
    print('  %-34s 同人 n=%-3d 中位%7.2f p95%7.2f 最大%7.2f | 异人 n=%-3d 最小%7.2f p5%7.2f '
          '| AUC %.3f 阈%6.2f 准确%5.2f%% 裕度%+7.2f'
          % (tag, m['nA'], m['a50'], m['a95'], m['amax'], m['nB'], m['bmin'], m['b05'],
             m['auc'], m['th'], m['acc'], m['bmin'] - m['a95']))


def collect(FP, kind, W=None, phase='tune', group='co'):
    A, B = [], []
    for (a, b, ph) in intra:
        if ph != phase: continue
        t = dist(FP, kind, a['sid'], b['sid'], W)
        if np.isfinite(t): A.append(t)
    src = inter_co if group == 'co' else inter_all
    for (a, b, ph, ov) in src:
        if ph != phase: continue
        t = dist(FP, kind, a['sid'], b['sid'], W)
        if np.isfinite(t): B.append(t)
    return np.array(A), np.array(B)


def dist(FP, kind, i, j, W=None):
    u = FP[i]; v = FP[j]
    d = u - v
    if kind == 'cos':
        a, b = u.ravel(), v.ravel()
        nu, nv = np.linalg.norm(a), np.linalg.norm(b)
        if nu < 1e-6 or nv < 1e-6: return np.nan
        c = float(a @ b) / (nu * nv)
        return math.degrees(math.acos(max(-1, min(1, c))))
    if kind == 'euc':
        return float(np.sqrt((d ** 2).sum()))
    if kind == 'euc_seg':
        return float(np.sqrt((d ** 2).sum(1)).mean())
    if kind == 'white':                 # W: (34,2)
        return float(np.sqrt((d ** 2 * W).sum()))
    if kind in ('white_seg', 'fisher_seg'):   # W: (34,)
        return float(np.sqrt(((d ** 2).sum(1) * W).sum()))
    raise ValueError(kind)


# ---------------- 白化 / Fisher 权重的拟合（只用 tune 同人 / 异人） ----------------
def fit_white(FP, mode='dim'):
    A, B = [], []
    for (a, b, ph) in intra:
        if ph == 'tune':
            A.append(FP[a['sid']] - FP[b['sid']])
    for (a, b, ph, ov) in inter_co:
        if ph == 'tune':
            B.append(FP[a['sid']] - FP[b['sid']])
    A = np.stack(A); B = np.stack(B)
    s2 = (A ** 2).mean(0) + 1e-6                      # (34,2)
    if mode == 'dim':
        W = 1.0 / s2
    elif mode == 'seg':
        W = 1.0 / s2.sum(1)                           # (34,)
    elif mode == 'fisher':
        mu_i = (A ** 2).sum((1, 2)).mean()            # 同人平均平方距离
        mu_e = (B ** 2).sum((1, 2)).mean()
        # 逐段：同人方差 vs 异人差异
        s2i = (A ** 2).mean(0).sum(1)
        s2e = (B ** 2).mean(0).sum(1)
        W = np.maximum(0.0, (s2e - s2i)) / (s2i + 1e-3)
        W = W / (W.mean() + 1e-9)
    return W


print('\n========== 一、距离度量（mean 估计器 + 置信度加权中值）==========')
FPm, PURm = build_fp('mean')
for kind, wname in (('cos', None), ('euc', None), ('euc_seg', None),
                    ('white', 'dim'), ('white_seg', 'seg'), ('fisher_seg', 'fisher')):
    W = None
    if wname:
        W = fit_white(FPm, wname)
    for ph in ('tune', 'val'):
        A, B = collect(FPm, kind, W, ph)
        show('%s%s · %s' % (kind, ('/' + wname) if wname else '', ph), metrics(A, B))

print('\n========== 二、估计器 A/B（白化欧氏 white_seg）==========')
for est in ('mean', 'med', 'm6', 'm14'):
    FP, _ = build_fp(est)
    W = fit_white(FP, 'seg')
    for ph in ('tune', 'val'):
        A, B = collect(FP, 'white_seg', W, ph)
        show('%s · %s' % (est, ph), metrics(A, B))

print('\n========== 三、聚合方式（mean + white_seg）==========')
for agg in ('wmed', 'wmean'):
    FP, _ = build_fp('mean', agg)
    W = fit_white(FP, 'seg')
    for ph in ('tune', 'val'):
        A, B = collect(FP, 'white_seg', W, ph)
        show('%s · %s' % (agg, ph), metrics(A, B))

print('\n========== 四、逐段权重（34 个，看看哪些部位真的带身份）==========')
FP, _ = build_fp('mean')
Wd = fit_white(FP, 'dim')
Ws = fit_white(FP, 'seg')
Wf = fit_white(FP, 'fisher')
print('%-9s %10s %10s %10s' % ('段', '1/σ²(段)', 'Fisher', '同人σ(a,b)'))
order = np.argsort(-Ws)
for j in order:
    print('  %-8s %10.3f %10.3f   (%5.2f,%5.2f)'
          % (NAMES[j], Ws[j], Wf[j], 1 / math.sqrt(Wd[j, 0]), 1 / math.sqrt(Wd[j, 1])))

print('\n========== 五、只看「强色段」的对照（离线诊断，不入生产）==========')
# 段内模长 < 阈值 的段直接剔除，看是否比白化更划算
for thr in (0.0, 2.0, 4.0, 6.0):
    W = fit_white(FP, 'seg')
    FP2 = FP.copy()
    m = np.linalg.norm(FP2, axis=2) * (1 / np.sqrt(W[None, :]))
    keep = m >= thr
    FP2 = FP2 * keep[:, :, None]
    for ph in ('tune', 'val'):
        A, B = collect(FP2, 'euc', None, ph)
        show('剔除弱色段<%.0f · %s' % (thr, ph), metrics(A, B))

print('\n========== 六、异人全场（含不同时段）做对照，防过拟合同场对 ==========')
W = fit_white(FP, 'seg')
for kind in ('cos', 'white_seg'):
    for ph in ('tune', 'val'):
        A, B = collect(FP, kind, W if kind != 'cos' else None, ph, group='all')
        show('%s · 全场 · %s' % (kind, ph), metrics(A, B))
