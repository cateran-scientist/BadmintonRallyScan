# -*- coding: utf-8 -*-
"""亮度 L 是不是「被灯光污染」了？（2026-12-10 00:2x）

用户质疑（12-09 23:5x 第 4 条）：
  「球场里不同位置的灯光条件不同，有时亮有时暗，为了去掉这个影响因素，特意没有加亮度。
    加了亮度没有使同人距离更远吗？」

三段取证：
  A. 同人对的 |ΔL| 是不是随时间间隔变大？（灯光漂移的直接指纹：隔得越远，灯越可能不同）
  B. 全帧背景亮度 bgL(t)（从 annot.mp4 取，避开人）与每段 L 的相关；L 的方差里有多少是灯光
  C. 把 L 换成「扣掉当帧背景亮度的 L'」，重新评估 EER：0.39% 还剩多少，同人距离有没有缩小

只读：annot.mp4 / chroma_lab3 npz / identity_labels。
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20
MIN_IN = 15
NF = 5

z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA3, MI3, CN = z['meta'], z['na'], z['ni'], z['ma3'], z['mi3'], z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D3 = NS * 3
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
NF_ALL = int(frame.max()) + 1

# ---------- A. 灯光漂移曲线 ----------
BGP = ROOT / 'sig' / ('bgL_%s.npy' % VAR)
if BGP.exists():
    bgL = np.load(BGP)
    print('复用背景亮度曲线 %s（%d 帧）' % (BGP.name, len(bgL)))
else:
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    bgL = np.full(NF_ALL, np.nan, np.float32)
    n = 0
    while n < NF_ALL:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr[::8, ::8], cv2.COLOR_BGR2LAB)[:, :, 0]
        bgL[n] = float(np.median(g))
        n += 1
        if n % 2000 == 0:
            print('  背景亮度 %d / %d' % (n, NF_ALL), flush=True)
    cap.release()
    np.save(BGP, bgL)
    print('已写', BGP.name, len(bgL))

bg = bgL[frame]
bg_med = float(np.nanmedian(bgL))
print('全帧中位亮度 %.1f；极差 %.1f ~ %.1f（p1~p99）'
      % (bg_med, np.nanpercentile(bgL, 1), np.nanpercentile(bgL, 99)))
print()

# ---------- 段结构 ----------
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
HEAD = set(['head0', 'head1'])
KEEP = np.array([nm not in HEAD for nm in NAMES])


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


def build(field_v, field_n, min_px, lsub=None):
    FP = np.full((len(segs), D3), np.nan, np.float32)
    VAL = np.zeros((len(segs), D3), bool)
    V3 = field_v.reshape(len(field_v), NS, 3)
    if lsub is not None:
        V3 = V3.copy(); V3[:, :, 0] -= lsub[:, None]
    for sx in segs:
        ks = sx['ks']
        V = V3[ks].reshape(len(ks), D3).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
        ok = (N >= min_px).repeat(3, 1) & (Wc > 0)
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


def run(tag, FP, VAL, dim_act, quiet=False):
    A = []; B = []; cache = {}
    for (a, b) in intra + inter:
        kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
        if kk not in cache:
            cache[kk] = sigma_w(FP, VAL, set(kk))
        w = cache[kk]
        u, v = FP[a['sid']], FP[b['sid']]
        m = VAL[a['sid']] & VAL[b['sid']] & np.isfinite(u) & np.isfinite(v)
        k = int(m.sum())
        d = float(np.sqrt((((u[m] - v[m]) ** 2) * w[m]).sum() * (dim_act / k))) if k >= 8 else np.nan
        (A if a['who'] == b['who'] else B).append(d)
    A = np.array(A); B = np.array(B)
    Af = A[np.isfinite(A)]; Bf = B[np.isfinite(B)]
    auc = float((Bf[:, None] > Af[None, :]).mean())
    best = (9.0, 0.0)
    for th in np.linspace(2, 80, 1600):
        e = ((Af > th).mean() + (Bf <= th).mean()) / 2
        if e < best[0]:
            best = (e, th)
    th = best[1]
    if not quiet:
        print('%-14s EER %5.2f%%  AUC %.4f  阈 %6.2f | 同人 中位 %5.2f  p90 %5.2f  max %5.2f | 异人 min %5.2f'
              % (tag, 100 * best[0], auc, th, np.median(Af), np.percentile(Af, 90), Af.max(), Bf.min()))
    return dict(tag=tag, eer=best[0], th=th, A=Af, B=Bf, auc=auc, margin=Bf.min() / Af.max())


def subset(FP, VAL, comps):
    idx = [3 * j + c for j in range(NS) for c in comps if NAMES[j] not in HEAD]
    return FP[:, idx], VAL[:, idx], len(idx)


print('=' * 100)
print('A. 同人对的亮度差，是不是随「两人相隔多久」变大？（灯光漂移指纹）')
print('=' * 100)
_cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
FPS = float(_cap.get(cv2.CAP_PROP_FPS)) or 25.0
_cap.release()
print('视频 %.1f fps ⇒ %d 帧 ≈ %.0f s' % (FPS, NF_ALL, NF_ALL / FPS))
pairs = []
for (a, b) in intra:
    ta = 0.5 * (a['f0'] + a['f1']); tb = 0.5 * (b['f0'] + b['f1'])
    gap = abs(ta - tb) / FPS
    def sm(sx):
        ks = sx['ks']
        m = np.zeros((len(ks), NS), bool)
        m[NA[ks] > 0] = True
        out = np.full((NS, 3), np.nan)
        for j in range(NS):
            s = m[:, j]
            if s.sum() >= 5:
                out[j] = np.median(MA3[ks][s, j, :], 0)
        return out
    A_, B_ = sm(a), sm(b)
    ok2 = np.isfinite(A_[:, 0]) & np.isfinite(B_[:, 0])
    if ok2.sum() < 8:
        continue
    d = np.abs(A_[ok2] - B_[ok2])
    pairs.append((gap, np.median(d[:, 0]), np.median(d[:, 1]), np.median(d[:, 2])))
pairs = np.array(pairs)
edges = [(0, 2), (2, 6), (6, 20), (20, 60), (60, 1e9)]
print('%14s %5s %10s %10s %10s' % ('时间间隔', '对数', '|ΔL|中位', '|Δa|中位', '|Δb|中位'))
for lo, hi in edges:
    s = (pairs[:, 0] >= lo) & (pairs[:, 0] < hi)
    if s.sum() == 0:
        continue
    print('%10s~%-4s %5d %10.2f %10.2f %10.2f'
          % ('%g s' % lo, '%g s' % hi if hi < 1e8 else '∞', int(s.sum()),
             pairs[s, 1].mean(), pairs[s, 2].mean(), pairs[s, 3].mean()))
print()
print('（若 |ΔL| 随间隔显著增大 ⇒ L 被灯光漂移污染；若基本持平 ⇒ L 这个通道是稳的）')
print()

print('=' * 100)
print('B. 全帧背景亮度与人物段 L 的耦合：L 的波动里有多少来自灯光')
print('=' * 100)
print('%10s %8s %12s %12s %10s' % ('段', '样本', 'std(L)', 'std(L-背景)', '解释率'))
for kind in ('torso', 'uarm', 'farm', 'thigh', 'shin'):
    js = [j for j, nm in enumerate(NAMES) if nm.startswith(kind)]
    L = MA3[:, js, 0].astype(float) if False else None
    sel = (NA[:, js] > 0)
    vals = MA3[:, js, 0]
    v = vals[sel]; b = np.broadcast_to(bg[:, None], vals.shape)[sel]
    s_raw = float(np.std(v))
    s_dev = float(np.std(v - b))
    print('%-10s %8d %12.2f %12.2f %9.1f%%'
          % (kind, int(sel.sum()), s_raw, s_dev, 100 * (1 - s_dev ** 2 / max(s_raw ** 2, 1e-9))))
print()
print('（std(L-背景) 是把每帧背景亮度整体扣掉之后的残差；解释率 = 1 - 残差²/原始²）')
print()

FP0, V0 = build(MA3, NA, 1)
FPn, Vn = build(MA3, NA, 1, lsub=bg - bg_med)
print('=' * 100)
print('C. 三个口径的严格交叉验证（阈值/距离都可比）')
print('=' * 100)
r1 = None
for tag, FP, VAL, comps in (('M0-ab', FP0, V0, (1, 2)),
                            ('M0-lab(原始L)', FP0, V0, (0, 1, 2)),
                            ('M0-lab(扣背景L)', FPn, Vn, (0, 1, 2)),
                            ('M0-L(原始)', FP0, V0, (0,)),
                            ('M0-L(扣背景)', FPn, Vn, (0,))):
    f, v, d = subset(FP, VAL, comps)
    run(tag, f, v, d)
print()

print('=' * 100)
print('D. 亮度按「人」看：同一个人的 L 跨全部段/时间漂多少')
print('=' * 100)
print('%-8s %10s %10s %10s %10s' % ('姓名', 'L中位', 'L p5~p95', '扣背景后p5~p95', '压缩比'))
for w in sorted(set(who.tolist())):
    s = who == w
    L = MA3[s][:, :, 0][NA[s] > 0]
    Ld = (MA3[s][:, :, 0] - np.broadcast_to(bg[s][:, None], NA[s].shape))[NA[s] > 0]
    p1, p2 = np.percentile(L, [5, 95]); q1, q2 = np.percentile(Ld, [5, 95])
    print('%-8s %10.1f %10s %10s %10.2f'
          % (LB['names'][w], np.median(L), '%.0f~%.0f' % (p1, p2), '%.0f~%.0f' % (q1, q2),
             (p2 - p1) / max(q2 - q1, 1e-6)))
