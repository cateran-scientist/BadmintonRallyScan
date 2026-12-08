# -*- coding: utf-8 -*-
"""色度指纹 A/B · 用人标真值（2026-12-09）

真值口径见任务书 §30B.1：
  同人   = who 相同、不同段（可来自不同追踪号）
  异人·同场 = who 不同且时间上有重叠（同帧共存 ⇒ 铁定两人）
  异人·全场 = who 不同（不限同场）
调参只用前 2:00（帧 < 3600），后 0:50 只验不调。

输入：sig/chroma_idlab_stats_ylp640_256.npz（_t_chroma_idlab_stats.py 产出）
只读，不写生产文件。
"""
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
CACHE = ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR)
FPS = 30.0
TUNE_END = 3600            # 前 2:00 调参
MIN_SEG_FRAMES = 12        # 段至少要 12 帧（0.4 s）才进评估
CAP_FRAMES = 200           # 每段最多用 200 帧（§26.2：帧数几乎不影响）
RNG = np.random.default_rng(7)

z = np.load(CACHE, allow_pickle=True)
META = z['meta']                  # frame, id, segidx, who, f0, f1, bw, bh, kpmin, kpmean
MEAN, MED, M6, M14 = z['mean'], z['med'], z['m6'], z['m14']
F6, F14, CNT, CONF = z['f6'], z['f14'], z['cnt'], z['conf']
BG, BGN = z['bg'], z['bgn'].ravel()
NAMES = [str(x) for x in z['names']]
NS = len(NAMES)
EST = {'mean': MEAN, 'med': MED, 'm6': M6, 'm14': M14}

LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
NAMES_HUMAN = LB['names']

frame = META[:, 0].astype(int)
tid = META[:, 1].astype(int)
segi = META[:, 2].astype(int)
who = META[:, 3].astype(int)
f0a = META[:, 4].astype(int)
f1a = META[:, 5].astype(int)
bw = META[:, 6]
bh = META[:, 7]
kpmin = META[:, 8]
kpmean = META[:, 9]
cnt = CNT
conf = CONF


# ---------------- 段 ----------------
class Seg:
    __slots__ = ('sid', 'tid', 'who', 'f0', 'f1', 'idx', 'n')

    def __init__(self, sid, tid, who, f0, f1, idx):
        self.sid = sid; self.tid = tid; self.who = who
        self.f0 = f0; self.f1 = f1; self.idx = idx; self.n = len(idx)


key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    segs.append(Seg(len(segs), t, int(who[ks[0]]), int(f0a[ks[0]]), int(f1a[ks[0]]), ks))
segs_all = list(segs)
segs = [s for s in segs if s.n >= MIN_SEG_FRAMES]
print('人标段 %d 个；≥%d 帧的 %d 个（覆盖帧 %d–%d），人数 %d'
      % (len(segs_all), MIN_SEG_FRAMES, len(segs), min(s.f0 for s in segs), max(s.f1 for s in segs),
         len(set(s.who for s in segs))))

by_who = {}
for s in segs:
    by_who.setdefault(s.who, []).append(s)
for w in sorted(by_who):
    ss = by_who[w]
    print('  who=%d %-4s 段 %2d 帧数 %5d 追踪号 %s'
          % (w, NAMES_HUMAN[w] if w < len(NAMES_HUMAN) else '?', len(ss),
             sum(x.n for x in ss), sorted(set(x.tid for x in ss))))

# ---------------- 段指纹（估计器 × 背景相减 × 聚合） ----------------
def wmedian_cols(V, W):
    """V,W: (n,d) → 逐列加权中位 (d,)"""
    o = np.argsort(V, axis=0)
    Vs = np.take_along_axis(V, o, axis=0)
    Ws = np.take_along_axis(W, o, axis=0)
    cw = np.cumsum(Ws, axis=0)
    tot = cw[-1]
    d = V.shape[1]
    half = tot / 2.0
    idx = np.clip((cw < half).sum(axis=0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(d)]


def wmean_cols(V, W):
    s = W.sum(axis=0)
    out = np.zeros(V.shape[1], np.float32)
    ok = s > 1e-9
    out[ok] = (V[:, ok] * W[:, ok]).sum(axis=0) / s[ok]
    return out


def build_fp(est_name, bgsub, agg, cap=CAP_FRAMES):
    """返回 (FP: dict sid -> (34,2) 聚合向量, VAL: dict sid -> (34,) 有效 0/1,
             WT: dict sid -> (34,) 段可靠度, CNTM: dict sid -> (34,) 平均像素数)"""
    A = EST[est_name]
    FP, VAL, WT, CNTM = {}, {}, {}, {}
    for s in segs:
        ks = s.idx
        if s.n > cap:
            ks = ks[np.linspace(0, s.n - 1, cap).astype(int)]
        V = A[ks].reshape(len(ks), NS * 2).copy()          # (n,68)
        if bgsub:
            bg = BG[ks]                                     # (n,2)
            bgr = np.zeros((len(ks), NS * 2), np.float32)
            bgr[:, 0::2] = bg[:, 0:1]
            bgr[:, 1::2] = bg[:, 1:2]
            V = V - bgr
        Wt = conf[ks].repeat(2, axis=1) > 0                 # (n,68) 有效
        Wc = np.where(conf[ks] > 0, conf[ks], 0).repeat(2, axis=1)
        if agg == 'wmed':
            Vf = np.where(Wt, V, np.nan)
            # 用 nan 安全的中位：把无效位置设成该列中位，权重 0
            colmed = np.nanmedian(Vf, axis=0)
            colmed = np.where(np.isfinite(colmed), colmed, 0.0)
            Vfill = np.where(Wt, V, colmed)
            out = wmedian_cols(Vfill, Wc.astype(np.float32))
        elif agg == 'wmean':
            Vf = np.where(Wt, V, 0.0)
            out = wmean_cols(Vf, Wc.astype(np.float32))
        else:  # med_eq
            Vf = np.where(Wt, V, np.nan)
            out = np.nanmedian(Vf, axis=0)
            out = np.where(np.isfinite(out), out, 0.0)
        FP[s.sid] = out.reshape(NS, 2).astype(np.float32)
        VAL[s.sid] = (cnt[ks].mean(axis=0) >= 8).astype(np.float32)
        CNTM[s.sid] = cnt[ks].mean(axis=0)
        WT[s.sid] = np.where(conf[ks].max(axis=0) > 0, conf[ks].mean(axis=0), 0.0).astype(np.float32)
    return FP, VAL, WT, CNTM


def norm_full(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else None


def dist(kind, a, b, w=None):
    """a,b: (34,2)。返回角度（度）。"""
    if kind == 'cos':                       # 整条 68 维余弦（现行口径）
        va, vb = norm_full(a.reshape(-1)), norm_full(b.reshape(-1))
        if va is None or vb is None:
            return np.nan
        return math.degrees(math.acos(max(-1.0, min(1.0, float(va @ vb)))))
    if kind == 'segeq':                     # 逐段余弦均值（每段封顶）
        na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
        ok = (na > 1e-6) & (nb > 1e-6)
        if not ok.any():
            return np.nan
        ca = (a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])
        ca = np.clip(ca, -1, 1)
        ww = np.ones(len(ca)) if w is None else w[ok]
        return math.degrees(math.acos(float(np.clip((ca * ww).sum() / max(1e-9, ww.sum()), -1, 1))))
    if kind == 'seqrel':                    # 逐段余弦 + 段内相对方向（去掉共同偏色）
        da = a - a.mean(axis=0); db = b - b.mean(axis=0)
        return dist('segeq', da, db, w)
    raise ValueError(kind)


# ---------------- 样本对 ----------------
def overlap_len(a, b):
    return max(0, min(a.f1, b.f1) - max(a.f0, b.f0) + 1)


intra = []      # (gap_frames, sid1, sid2, phase)
for w, ss in by_who.items():
    for a, b in combinations(ss, 2):
        gap = max(0, max(a.f0, b.f0) - min(a.f1, b.f1))
        phase = 'tune' if max(a.f1, b.f1) < TUNE_END else ('val' if min(a.f0, b.f0) >= TUNE_END else 'mid')
        intra.append((gap, a, b, phase))

inter_co = []
inter_all = []
all_segs = segs
for a, b in combinations(all_segs, 2):
    if a.who == b.who:
        continue
    ov = overlap_len(a, b)
    phase = 'tune' if max(a.f1, b.f1) < TUNE_END else ('val' if min(a.f0, b.f0) >= TUNE_END else 'mid')
    inter_all.append((ov, a, b, phase))
    if ov >= 5:
        inter_co.append((ov, a, b, phase))

print('同人对 %d（tune %d / val %d）；异人同场对 %d（tune %d / val %d）；异人全场对 %d'
      % (len(intra), sum(1 for x in intra if x[3] == 'tune'), sum(1 for x in intra if x[3] == 'val'),
         len(inter_co), sum(1 for x in inter_co if x[3] == 'tune'), sum(1 for x in inter_co if x[3] == 'val'),
         len(inter_all)))


def metrics(A, B):
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    if len(A) < 5 or len(B) < 5:
        return None
    q = lambda v, p: float(np.sort(v)[int(min(len(v) - 1, len(v) * p))])
    a2 = RNG.choice(A, size=min(3000, len(A)), replace=False)
    b2 = RNG.choice(B, size=min(3000, len(B)), replace=False)
    auc = float((b2[:, None] > a2[None, :]).mean() + 0.5 * (b2[:, None] == a2[None, :]).mean())
    best = (9e9, 0.0)
    for th in np.arange(2, 120, 0.5):
        e = (a2 > th).mean() + (b2 < th).mean()
        if e < best[0]:
            best = (e, th)
    return dict(nA=len(A), nB=len(B), a50=q(A, .5), a95=q(A, .95), amax=A.max(),
                bmin=B.min(), b05=q(B, .05), b50=q(B, .5),
                auc=auc, th=best[1], acc=100 * (1 - best[0] / 2.0))


def evaluate(FP, kind, wt=None, phase='tune'):
    A = []
    for (gap, a, b, ph) in intra:
        if ph != phase:
            continue
        d = dist(kind, FP[a.sid], FP[b.sid], None if wt is None else np.minimum(wt[a.sid], wt[b.sid]))
        if np.isfinite(d):
            A.append(d)
    B = []
    for src in (inter_co,):
        for (ov, a, b, ph) in src:
            if ph != phase:
                continue
            d = dist(kind, FP[a.sid], FP[b.sid], None if wt is None else np.minimum(wt[a.sid], wt[b.sid]))
            if np.isfinite(d):
                B.append(d)
    return metrics(np.array(A), np.array(B))


def show(tag, m):
    if m is None:
        print('  %-40s 样本不足' % tag); return
    print('  %-40s 同人 n=%-4d 中位%6.1f p95%6.1f 最大%6.1f | 异人 n=%-4d 最小%6.1f p5%6.1f '
          '| AUC %.3f 最佳阈%5.1f° 准确%.2f%% 裕度%+6.1f'
          % (tag, m['nA'], m['a50'], m['a95'], m['amax'], m['nB'], m['bmin'], m['b05'],
             m['auc'], m['th'], m['acc'], m['bmin'] - m['a95']))


print('\n================ 基线（现行口径：mean + 置信度加权中值 + 整条余弦）================')
FP0, VAL0, WT0, CNT0 = build_fp('mean', False, 'wmed')
for ph in ('tune', 'val'):
    show('现行 · %s' % ph, evaluate(FP0, 'cos', phase=ph))

print('\n================ 估计器 A/B（都 + 置信度加权中值 + 整条余弦）================')
for est in ('mean', 'med', 'm6', 'm14'):
    FP, VAL, WT, _ = build_fp(est, False, 'wmed')
    for ph in ('tune', 'val'):
        show('%s · %s' % (est, ph), evaluate(FP, 'cos', phase=ph))

print('\n================ 背景相减 A/B ================')
for est in ('mean', 'med', 'm6', 'm14'):
    FP, VAL, WT, _ = build_fp(est, True, 'wmed')
    for ph in ('tune', 'val'):
        show('%s +bgsub · %s' % (est, ph), evaluate(FP, 'cos', phase=ph))

print('\n================ 聚合方式 A/B（mean 估计器）================')
for agg in ('wmed', 'wmean', 'med_eq'):
    FP, VAL, WT, _ = build_fp('mean', False, agg)
    for ph in ('tune', 'val'):
        show('mean/%s · %s' % (agg, ph), evaluate(FP, 'cos', phase=ph))

print('\n================ 距离度量 A/B（mean + 置信度加权中值）================')
for kind in ('cos', 'segeq', 'seqrel'):
    for wmode in (None, 'conf'):
        wt = WT0 if wmode else None
        for ph in ('tune', 'val'):
            show('%s/%s · %s' % (kind, wmode or 'eq', ph), evaluate(FP0, kind, wt, phase=ph))

print('\n================ 同人按时间间隔分层（现行口径，tune+val 全部）================')
A_by_gap = {0: [], 1: [], 2: []}
for (gap, a, b, ph) in intra:
    d = dist('cos', FP0[a.sid], FP0[b.sid])
    if not np.isfinite(d):
        continue
    k = 0 if gap <= 30 else (1 if gap <= 300 else 2)
    A_by_gap[k].append(d)
for k, lab in ((0, '≤1 s'), (1, '1–10 s'), (2, '>10 s（下场再上来那档）')):
    v = np.array(A_by_gap[k])
    if len(v):
        print('  Δt %-24s n=%-4d 中位%6.1f p95%6.1f 最大%6.1f' % (lab, len(v), np.median(v),
                                                               np.percentile(v, 95), v.max()))

# ---------------- 最难的对（供出图核对） ----------------
rows = []
for (gap, a, b, ph) in intra:
    d = dist('cos', FP0[a.sid], FP0[b.sid])
    if np.isfinite(d):
        rows.append((d, '同人', a, b))
rows.sort(reverse=True, key=lambda x: x[0])
print('\n=== 同人角最大的 8 对（疑似标签/掩膜问题）===')
for (d, _, a, b) in rows[:8]:
    print('  %.1f°  #%d(who=%s %s–%s)  vs  #%d(who=%s %s–%s)'
          % (d, a.tid, NAMES_HUMAN[a.who], a.f0, a.f1, b.tid, NAMES_HUMAN[b.who], b.f0, b.f1))

rows2 = []
for (ov, a, b, ph) in inter_co:
    d = dist('cos', FP0[a.sid], FP0[b.sid])
    if np.isfinite(d):
        rows2.append((d, a, b, ov))
rows2.sort(key=lambda x: x[0])
print('\n=== 异人同场角最小的 8 对（真·难例）===')
for (d, a, b, ov) in rows2[:8]:
    print('  %.1f°  #%d(%s %s–%s)  vs  #%d(%s %s–%s)  共存 %d 帧'
          % (d, a.tid, NAMES_HUMAN[a.who], a.f0, a.f1, b.tid, NAMES_HUMAN[b.who], b.f0, b.f1, ov))
