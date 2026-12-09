# -*- coding: utf-8 -*-
"""人形内亮度自标准化 + M1 差值到底是不是巧合（2026-12-10 00:5x）

用户三条：
 (1)「没有用人形掩膜吗？那不就和 M0 一样被背景污染？」→ 复核 M1 到底改了什么。
 (2)「你说 M1 差的原因不成立，M1 差只是巧合」→ 配对自助法直接回答：差值是不是 1 对样本。
 (3)「能不能把一个人形内的亮度先标准化，消除场地不同位置的灯光影响」→ 本脚本主实验。

自标准化三种口径（都在 M0 掩膜上做，不引入掩膜变量）：
   body   L' = L − 本人形加权平均 L（na 加权的 34 段均值，近似"这个人整体多亮"）
   torso  L' = L − 躯干 L（躯干面积最大、布料稳定）
   ratio  L' = L × 128 / 本人形平均 L（乘性，对应线性域的曝光差）

评价与 §31.4 完全一致（严格交叉验证 + 段长 ≥20 帧 + 按有效维折算）。
末尾附本机 CPU 单张推理耗时实测（给"成本"表一个锚点）。
"""
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20
MIN_IN = 15
NF = 5

z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA3, MI3, CN = z['meta'], z['na'], z['ni'], z['ma3'], z['mi3'], z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D3 = NS * 3
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < MIN_SEG:
        continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]

TOR = [j for j, nm in enumerate(NAMES) if nm.startswith('torso')]
HEAD = [j for j, nm in enumerate(NAMES) if nm.startswith('head')]
BODY = [j for j in range(NS) if j not in HEAD]


def wmed(V, W, ok):
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v); v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


def build(field_v, field_n, min_px, lmode=None):
    """lmode: None / ('body',) / ('torso',) / ('ratio',) —— 只改 L 通道"""
    FP = np.full((len(segs), D3), np.nan, np.float32)
    VAL = np.zeros((len(segs), D3), bool)
    V3 = field_v.reshape(len(field_v), NS, 3).astype(np.float32)
    if lmode is not None:
        Lraw = V3[:, :, 0]
        Wt = np.where(field_n > 0, field_n, 0).astype(np.float32)
        if lmode[0] == 'torso':
            sub = TOR
            wsum = Wt[:, sub].sum(1)
            ref = (Lraw[:, sub] * Wt[:, sub]).sum(1) / np.maximum(wsum, 1)
            ref = np.where(wsum > 0, ref, np.nan)
        else:
            sub = BODY
            wsum = Wt[:, sub].sum(1)
            ref = (Lraw[:, sub] * Wt[:, sub]).sum(1) / np.maximum(wsum, 1)
            ref = np.where(wsum > 0, ref, np.nan)
        if lmode[0] == 'ratio':
            V3[:, :, 0] = Lraw * 128.0 / np.maximum(ref[:, None], 1.0)
        else:
            V3[:, :, 0] = Lraw - ref[:, None]
    for sx in segs:
        ks = sx['ks']
        V = V3[ks].reshape(len(ks), D3)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
        ok = (N >= min_px).repeat(3, 1) & (Wc > 0) & np.isfinite(V)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


def sigma_w(FP, VAL, skip):
    DW = FP.shape[1]
    s = np.zeros(DW); c = np.zeros(DW)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL[a['sid']] & VAL[b['sid']]
        d = FP[a['sid']] - FP[b['sid']]
        s[m] += d[m] ** 2
        c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def dist_array(FP, VAL, dim_act):
    """返回 intra 与 inter 的距离向量（顺序与 intra/inter 一致）"""
    A = np.full(len(intra), np.nan); B = np.full(len(inter), np.nan)
    cache = {}
    for arr, lst in ((A, intra), (B, inter)):
        for i, (a, b) in enumerate(lst):
            kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
            if kk not in cache:
                cache[kk] = sigma_w(FP, VAL, set(kk))
            w = cache[kk]
            u, v = FP[a['sid']], FP[b['sid']]
            m = VAL[a['sid']] & VAL[b['sid']] & np.isfinite(u) & np.isfinite(v)
            k = int(m.sum())
            if k >= 8:
                arr[i] = float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim_act / k)))
    return A, B


def eer_of(A, B, grid=600):
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    if len(Af) == 0 or len(Bf) == 0:
        return np.nan, np.nan
    best = (9.0, 0.0)
    for th in np.linspace(2, 60, grid):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    return best[0], best[1]


def subset(FP, VAL, comps):
    idx = [3 * j + c for j in range(NS) for c in comps if NAMES[j] not in ('head0', 'head1')]
    return FP[:, idx], VAL[:, idx], len(idx)


def report(tag, FP, VAL):
    f, v, d = subset(FP, VAL, (0, 1, 2))
    A, B = dist_array(f, v, d)
    e, th = eer_of(A, B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    print('%-16s EER %5.2f%%  阈 %6.2f | 同人 中位 %5.2f p90 %5.2f max %5.2f | 异人 min %5.2f | 余量 %.2f | 同人错 %d 异人错 %d'
          % (tag, 100 * e, th, np.median(Af), np.percentile(Af, 90), Af.max(), Bf.min(),
             Bf.min() / Af.max(), int((Af > th).sum()), int((Bf <= th).sum())))
    return e, A, B


print('段 %d / 同人对 %d / 异人同场对 %d' % (len(segs), len(intra), len(inter)))
print()

# ---------- 先看「本人形平均亮度」是不是灯光代理 ----------
bg = np.load(ROOT / 'sig' / ('bgL_%s.npy' % VAR))
Wt = np.where(NA > 0, NA, 0).astype(np.float32)
Lr = MA3.reshape(len(MA3), NS, 3)[:, :, 0].astype(np.float32)
Lr = np.where(NA > 0, Lr, 0)
bmean = (Lr * Wt).sum(1) / np.maximum(Wt.sum(1), 1)
tmean = (Lr[:, TOR] * Wt[:, TOR]).sum(1) / np.maximum(Wt[:, TOR].sum(1), 1)
bgt = bg[frame]
print('=' * 108)
print('A. 「本人形平均亮度」跟背景亮度有多相关？（若相关高 ⇒ 它确实是灯光代理，减掉它才有效）')
print('=' * 108)
ok = np.isfinite(bmean) & np.isfinite(bgt)
print('  人形平均 L vs 背景 L： Pearson r = %.3f（n=%d）' % (np.corrcoef(bmean[ok], bgt[ok])[0, 1], ok.sum()))
print('  躯干平均 L vs 背景 L： Pearson r = %.3f' % (np.corrcoef(tmean[ok], bgt[ok])[0, 1]))
print('  人形平均 L 的 p5~p95 = %.0f ~ %.0f（跨度 %.0f）'
      % (np.percentile(bmean[ok], 5), np.percentile(bmean[ok], 95),
         np.percentile(bmean[ok], 95) - np.percentile(bmean[ok], 5)))
print('  背景 L 的 p5~p95 = %.0f ~ %.0f（跨度 %.0f）'
      % (np.percentile(bgt[ok], 5), np.percentile(bgt[ok], 95),
         np.percentile(bgt[ok], 95) - np.percentile(bgt[ok], 5)))
print()

print('=' * 108)
print('B. 四种 L 口径（M0 掩膜不变，只改亮度怎么算）')
print('=' * 108)
FP0, V0 = build(MA3, NA, 1)
print('%-16s %s' % ('口径', '（L 原文 / L−人形均值 / L−躯干 / L×128/人形均值）'))
e0, A0, B0 = report('M0-lab 原样', FP0, V0)
FPb, Vb = build(MA3, NA, 1, lmode=('body',))
eb, Ab, Bb = report('M0-lab 扣人形均值', FPb, Vb)
FPt, Vt = build(MA3, NA, 1, lmode=('torso',))
et, At, Bt = report('M0-lab 扣躯干', FPt, Vt)
FPr, Vr = build(MA3, NA, 1, lmode=('ratio',))
er, Ar, Br = report('M0-lab 乘性归一', FPr, Vr)
print()

# ---------- M1 到底差在哪：配对自助 ----------
print('=' * 108)
print('C. M1 与 M0 的差，是不是「1 对样本」的事？（配对自助 1000 次，同一批重采样同时评两版）')
print('=' * 108)
FP1, V1 = build(MI3, NI, MIN_IN)
f1, v1, d1 = subset(FP1, V1, (0, 1, 2))
A1, B1 = dist_array(f1, v1, d1)
e1, th1 = eer_of(A1, B1)
print('M0-lab EER %.2f%%（同人错 %d / %d，异人错 %d / %d）'
      % (100 * e0, int((A0[np.isfinite(A0)] > eer_of(A0, B0)[1]).sum()), int(np.isfinite(A0).sum()),
         int((B0[np.isfinite(B0)] <= eer_of(A0, B0)[1]).sum()), int(np.isfinite(B0).sum())))
print('M1-lab EER %.2f%%（同人错 %d / %d，异人错 %d / %d）'
      % (100 * e1, int((A1[np.isfinite(A1)] > th1).sum()), int(np.isfinite(A1).sum()),
         int((B1[np.isfinite(B1)] <= th1).sum()), int(np.isfinite(B1).sum())))
print()
rng = np.random.default_rng(20261210)
ia = np.where(np.isfinite(A0) & np.isfinite(A1))[0]
ib = np.where(np.isfinite(B0) & np.isfinite(B1))[0]
ds = []
for _ in range(1000):
    sa = rng.choice(ia, len(ia), replace=True)
    sb = rng.choice(ib, len(ib), replace=True)
    x0 = eer_of(A0[sa], B0[sb], grid=200)[0]
    x1 = eer_of(A1[sa], B1[sb], grid=200)[0]
    ds.append(100 * (x1 - x0))
ds = np.array(ds)
print('M1−M0 的 EER 差（百分点）：中位 %+.2f，90%% 区间 [%+.2f, %+.2f]，M1 更好的比例 %.1f%%'
      % (np.median(ds), np.percentile(ds, 5), np.percentile(ds, 95), 100 * (ds < 0).mean()))
print('口径分辨率：同人 1 对 = %.2f 个百分点，异人 1 对 = %.2f 个百分点'
      % (100.0 / len(ia) / 2, 100.0 / len(ib) / 2))
print()

# ---------- 单张推理耗时（成本表的锚点）----------
print('=' * 108)
print('D. 本机单张推理耗时（给「成本」表一个锚点，CPU / onnxruntime）')
print('=' * 108)
import onnxruntime as ort
sess = ort.InferenceSession(str(ROOT / 'models/pose_estimation_mediapipe_2023mar.onnx'),
                            providers=['CPUExecutionProvider'])
iname = sess.get_inputs()[0].name
x = np.random.rand(1, 256, 256, 3).astype(np.float32)
sess.run(None, {iname: x})
t0 = time.time()
N = 60
for _ in range(N):
    sess.run(None, {iname: x})
dt = (time.time() - t0) / N * 1000
sz = Path(ROOT / 'models/pose_estimation_mediapipe_2023mar.onnx').stat().st_size / 1e6
print('  现役姿态模型（256×256 输入，输出含人形掩膜）：%.1f ms/张，模型文件 %.1f MB' % (dt, sz))
print('  18552 张裁剪全跑一遍 ≈ %.1f 分钟（单进程，仅推理）' % (dt * 18552 / 60000.0))
