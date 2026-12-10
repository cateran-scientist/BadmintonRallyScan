# -*- coding: utf-8 -*-
"""落 22 段 / 66 维身份模型文件（2026-12-10 14:3x）

配置：躯干 6 / 大腿上 4 / 膝每侧 4 / 小腿下 3 / 双脚 1 = 22 段 × (L,a,b) = 66 维。
依据：留一人验证里它的 d′ 最小值在两种距离下都最高（欧氏 6.10 / 夹角 6.41），
      逐折配对比较不稳定，所以这是「最差折最好」，不是「更好」。

写新文件 chroma_idlab_model_g22.json，**不覆盖**现有 chroma_idlab_model.json
（项目收拢只认 model/chroma_idlab_model.json 这个固定名，换过去要用户自己改名）。
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
MIN_SEG = 20
MIN_PX = 8
CFG = dict(n_torso=6, n_up=4, n_knee=4, n_dn=3)

z = np.load(P.out('fine_seg_%s.npz' % VAR), allow_pickle=True)
F, FN, DONE, META = z['f'], z['fn'], z['done'], z['meta']
NF_T, NF_L, NF_F = int(z['nf_t']), int(z['nf_l']), int(z['nf_f'])
FN = FN.astype(np.float32)
HN, _LB = P.load_idlab(VAR)

O_TH_L = NF_T
O_TH_R = NF_T + NF_L
O_SH_L = NF_T + 2 * NF_L
O_SH_R = NF_T + 3 * NF_L
O_F_L = NF_T + 4 * NF_L
O_F_R = O_F_L + NF_F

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
NSEG = len(segs)
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
inter = [(a, b) for a, b in combinations(segs, 2)
         if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def chop(n, k):
    out = [[] for _ in range(k)]
    for i in range(n):
        b = min(k - 1, int(((i + 0.5) / n) * k))
        out[b].append(i)
    return out


def leg_side(n_up, n_knee, n_dn, side):
    off = 0 if side == 'L' else NF_L
    up = [[O_TH_L + off + i for i in c] for c in chop(16, n_up)]
    kb = [O_TH_L + off + i for i in range(16, 24)] + [O_SH_L + off + i for i in range(8)]
    knee = [[kb[i] for i in c] for c in chop(16, n_knee)]
    dn = [[O_SH_L + off + (i + 8) for i in c] for c in chop(16, n_dn)]
    return up, knee, dn


def make_groups(n_torso, n_up, n_knee, n_dn):
    g, names, spec = [], [], []
    for j, c in enumerate(chop(NF_T, n_torso)):
        g.append(list(c)); names.append('torso%d' % j)
        spec.append('躯干梯形 肩→髋 t∈[%.4f,%.4f]' % (c[0] / NF_T, (c[-1] + 1) / NF_T))
    upL, kneeL, dnL = leg_side(n_up, n_knee, n_dn, 'L')
    upR, kneeR, dnR = leg_side(n_up, n_knee, n_dn, 'R')
    for j in range(n_up):
        g.append(upL[j] + upR[j]); names.append('thighUp%d' % j)
        a, b = upL[j][0] - O_TH_L, upL[j][-1] - O_TH_L + 1
        spec.append('大腿胶囊 髋→膝 t∈[%.4f,%.4f]（左右合并）' % (a / NF_L, b / NF_L))
    for j in range(n_knee):
        for side, kn in (('L', kneeL), ('R', kneeR)):
            g.append(kn[j]); names.append('knee%s%d' % (side, j))
            a, b = kn[j][0], kn[j][-1] + 1
            spec.append('膝 = 大腿 t∈[%.4f,1] ∪ 小腿 t∈[0,%.4f] 的第 %d/%d 段（%s 侧）'
                        % (16 / NF_L, 8 / NF_L, j + 1, n_knee, side))
    for j in range(n_dn):
        g.append(dnL[j] + dnR[j]); names.append('shinDn%d' % j)
        a, b = dnL[j][0] - O_SH_L, dnL[j][-1] - O_SH_L + 1
        spec.append('小腿胶囊 膝→踝 t∈[%.4f,%.4f]（左右合并）' % (a / NF_L, b / NF_L))
    g.append(list(range(O_F_L, O_F_L + NF_F)) + list(range(O_F_R, O_F_R + NF_F)))
    names.append('feet')
    spec.append('双脚踝点矩形盒全高（左右合并）')
    return g, names, spec


def build(groups):
    nseg = len(groups)
    FP = np.full((NSEG, nseg * 3), np.nan, np.float32)
    VAL = np.zeros((NSEG, nseg * 3), bool)
    for sx in segs:
        ks = sx['ks']
        VV = np.full((len(ks), nseg, 3), np.nan, np.float32)
        for gi, ix in enumerate(groups):
            w = FN[np.ix_(ks, ix)]
            c = w.sum(1)
            s = np.nansum(F[np.ix_(ks, ix)] * w[:, :, None], axis=1)
            ok = c >= MIN_PX
            VV[ok, gi] = s[ok] / c[ok, None]
        for gi in range(nseg):
            v = VV[:, gi, :]
            ok = np.isfinite(v[:, 0])
            if ok.any():
                FP[sx['sid'], 3 * gi:3 * gi + 3] = np.median(v[ok], 0)
                VAL[sx['sid'], 3 * gi:3 * gi + 3] = True
    return FP, VAL


g, names, spec = make_groups(**CFG)
FP_, VAL_ = build(g)
dim = FP_.shape[1]

s = np.zeros(dim); c = np.zeros(dim)
for (a, b) in intra:
    m = VAL_[a['sid']] & VAL_[b['sid']]
    d = FP_[a['sid']] - FP_[b['sid']]
    s[m] += d[m] ** 2
    c[m] += 1
s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
mu = float(np.nanmean(s2))
s2 = np.where(np.isfinite(s2), s2, mu)
w = 1.0 / (s2 + 0.1 * mu + 0.0025)


def pair_dists(pairs):
    out = np.full(len(pairs), np.nan)
    for n_, (a, b) in enumerate(pairs):
        u, v = FP_[a['sid']], FP_[b['sid']]
        m = VAL_[a['sid']] & VAL_[b['sid']] & np.isfinite(u) & np.isfinite(v)
        k = int(m.sum())
        if k < max(2, min(8, dim)):
            continue
        out[n_] = np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim / k))
    return out


A = pair_dists(intra); B = pair_dists(inter)
Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]

# 零错区间：同人全部 < 异人全部 ⇒ 阈值取区间中点（余量最大处），比「EER 最低的第一格」稳
lo, hi = float(Af.max()), float(Bf.min())
th_mid = 0.5 * (lo + hi)
best_e, best_th = 9.0, None
for th in np.arange(6, 40, 0.05):
    e = ((Af > th).mean() + (Bf <= th).mean()) / 2
    if e < best_e - 1e-12:
        best_e, best_th = float(e), float(th)
dp = float((Bf.mean() - Af.mean()) / np.sqrt(0.5 * (Af.std(ddof=1) ** 2 + Bf.std(ddof=1) ** 2)))

old = json.load(open(P.cache_json(VAR, 'chroma_idlab_model'), encoding='utf-8'))

out = dict(
    schema=2, variant=VAR, saved='2026-12-10',
    note=('22 段 (L,a,b) 指纹 = 66 维；躯干6/大腿上4/膝每侧4/小腿下3/双脚1；'
          '段内跨帧置信度加权中值；逐维白化欧氏距离 d=sqrt(Σ((Δ/σ)²)·dim/k)；'
          'σ² 由人标同人对估，权重 w=1/(σ²+0.1·mean(σ²)+0.0025)；'
          '几何：躯干=肩髋四边形 24 等分，大腿/小腿=圆头胶囊 r=max(3,round(0.09×框宽)) 24 等分，'
          '脚=踝点矩形盒 半宽 max(3,round(0.06×框宽))、纵向 12 等分；段内全部像素，不与人形掩膜求交'),
    config=dict(n_torso=CFG['n_torso'], n_up=CFG['n_up'], n_knee=CFG['n_knee'],
                n_dn=CFG['n_dn'], feet=1, merged_sides=True),
    names_segments=names,
    segments=spec,
    sigma=[float(x) for x in np.sqrt(s2)],
    weight=[float(x) for x in w],
    shrink=dict(lam=0.1, mu=mu, eps=0.0025),
    threshold=float(th_mid),
    threshold_zero_err_range=[lo, hi],
    threshold_eer_scan=best_th,
    eer=float(best_e),
    dprime=dp,
    stats=dict(intra_n=int(len(Af)), intra_p50=float(np.median(Af)),
               intra_p95=float(np.percentile(Af, 95)), intra_max=lo,
               inter_n=int(len(Bf)), inter_min=hi,
               inter_p5=float(np.percentile(Bf, 5)),
               auc=float((Bf[:, None] > Af[None, :]).mean())),
    labels=old.get('labels', {}),
    provenance=dict(
        source='sig/fine_seg_%s.npz（144 细带缓存）' % VAR,
        lopo='留一人验证：欧氏 d′ 均值 9.49 / 最小 6.10；夹角 d′ 均值 8.94 / 最小 6.41；'
             '逐折配对不稳定（对现行/8-6-4-1/联合峰 均 3胜3负）',
        caveat='阈值是绝对距离，只在这一个场馆标定过，跨场馆需重扫'),
)

dst = Path(P.cache_json(VAR, 'chroma_idlab_model')).parent / 'chroma_idlab_model_g22.json'
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')

print('段 %d / 维 %d' % (len(g), dim))
print('段名：' + ' '.join(names))
for n_, sp in zip(names, spec):
    print('  %-10s %s' % (n_, sp))
print()
print('同人 %d 对：p50 %.2f  p95 %.2f  max %.2f' % (len(Af), np.median(Af), np.percentile(Af, 95), lo))
print('异人 %d 对：min %.2f  p5 %.2f  p50 %.2f' % (len(Bf), hi, np.percentile(Bf, 5), np.median(Bf)))
print('零错区间 [%.2f, %.2f] → 阈值取中点 %.2f' % (lo, hi, th_mid))
print('EER 扫描最优点 %.2f（EER %.2f%%）' % (best_th, 100 * best_e))
print('d′ %.2f   AUC %.5f' % (dp, out['stats']['auc']))
print('σ 范围 %.2f ~ %.2f' % (float(np.sqrt(s2).min()), float(np.sqrt(s2).max())))
print()
print('已写：%s' % dst)
print('（未覆盖 chroma_idlab_model.json；项目收拢只认 model/chroma_idlab_model.json 这个固定名）')
