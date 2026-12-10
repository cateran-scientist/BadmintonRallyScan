# -*- coding: utf-8 -*-
"""色度「同一人最大角」的干净版重算。

§46 报告的「同一人最大 36.9°」经抽帧核实**不是同一个人**（#22 在 0:57.77 被错分给
另一个人：前半是深色上衣+浅色长裤，后半是粉色上衣+黑短裤）。所以那个数字被污染了。

本脚本用**与色度无关的独立信号**找出被错分的段，再重算类内分布：
  判据 A：段内相邻样本的**框宽 / 框高**单步相对变化 > 25%
          （真人的框不可能一帧（1/30 s）内宽一半）
  判据 B：段内前后两半的**框宽中位**相差 > 20% 或 **框高中位**相差 > 15%
  判据 C：段内地面位置出现 > 1.0 m 的单步跳变

只读，不解码视频（只用缓存 sig/chroma_agg_<变体>.npz + _t_tracks_new_<变体>.json）。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = sys.argv[1] if len(sys.argv) > 1 else 'ylp640_256'
GAP_MAX = 30
FAR_M = 2.0
STEP_TOL = 0.25          # 判据 A
HALF_W_TOL = 0.20        # 判据 B
HALF_H_TOL = 0.15
JUMP_M = 1.0             # 判据 C

z = np.load(ROOT / 'sig' / ('chroma_agg_%s.npz' % VAR), allow_pickle=True)
META, VEC, WGT = z['meta'], z['vec'], z['wgt']
fidx = META[:, 0].astype(int)
ids = META[:, 1].astype(int)
gx, gy = META[:, 2], META[:, 3]

TR = json.load(open(ROOT / ('_t_tracks_new_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

# (帧, 追踪号) -> 框宽高（像素）
BOX = {}
for f, r in enumerate(ROWS):
    for e in r['dets']:
        bb = e.get('bbox')
        if bb and len(bb) >= 4:
            BOX[(f, e['id'])] = ((bb[2] - bb[0]) * 1920.0, (bb[3] - bb[1]) * 1080.0)

NAMES = ['torso%d' % j for j in range(4)]
for base in ('uarm', 'farm', 'thigh', 'shin'):
    for side in ('L', 'R'):
        for j in range(3):
            NAMES.append('%s%s%d' % (base, side, j))
for side in ('L', 'R'):
    for j in range(2):
        NAMES.append('foot%s%d' % (side, j))
NAMES += ['head0', 'head1']
NS = len(NAMES)

order = np.lexsort((fidx, ids))
seg_of = np.zeros(len(ids), np.int32)
segs = []
cur = -1; prev_id = None; prev_f = None
for k in order:
    i = int(ids[k]); f = int(fidx[k])
    if i != prev_id or prev_f is None or f - prev_f > GAP_MAX:
        cur += 1
        segs.append([cur, i, f, f, 1])
    else:
        segs[cur][3] = f
        segs[cur][4] += 1
    seg_of[k] = cur
    prev_id = i; prev_f = f


def wmedian(vals, wts):
    n, d = vals.shape
    out = np.zeros(d, np.float32)
    for j in range(d):
        o = np.argsort(vals[:, j])
        cw = np.cumsum(wts[o])
        if cw[-1] <= 0:
            continue
        k = int(np.searchsorted(cw, cw[-1] / 2.0))
        out[j] = vals[o[min(k, n - 1)], j]
    return out


def fp_of(ks, weighted):
    V = VEC[ks]; W = WGT[ks]
    fp = np.zeros(NS * 2, np.float32)
    for j in range(NS):
        wj = W[:, j] if weighted else (W[:, j] > 0).astype(np.float32)
        if wj.sum() <= 0:
            continue
        fp[j * 2:j * 2 + 2] = wmedian(V[:, j * 2:j * 2 + 2], wj)
    nn = float(np.linalg.norm(fp))
    return fp / nn if nn > 1e-6 else None


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


# ---------------- 逐段体检 ----------------
rows = []
for s in segs:
    sid, tid, f0, f1, n = s
    ks = np.where(seg_of == sid)[0]
    if len(ks) < 20:
        continue
    mid = len(ks) // 2
    ka, kb = ks[:mid], ks[mid:]
    fa = fp_of(ka, False); fb = fp_of(kb, False)
    if fa is None or fb is None:
        continue
    # 框尺寸序列
    bw = []; bh = []
    for k in ks:
        b = BOX.get((int(fidx[k]), int(tid)))
        bw.append(b[0] if b else np.nan); bh.append(b[1] if b else np.nan)
    bw = np.array(bw); bh = np.array(bh)
    ok = np.isfinite(bw) & np.isfinite(bh)
    if ok.sum() < 10:
        continue
    dw = np.abs(np.diff(bw[ok])) / np.maximum(1e-6, bw[ok][:-1])
    dh = np.abs(np.diff(bh[ok])) / np.maximum(1e-6, bh[ok][:-1])
    stepW = float(np.nanmax(dw)); stepH = float(np.nanmax(dh))
    wa = float(np.nanmedian(bw[:mid])); wb = float(np.nanmedian(bw[mid:]))
    ha = float(np.nanmedian(bh[:mid])); hb = float(np.nanmedian(bh[mid:]))
    halfW = abs(wa - wb) / max(1e-6, min(wa, wb))
    halfH = abs(ha - hb) / max(1e-6, min(ha, hb))
    # 地面跳变
    gxx = gx[ks]; gyy = gy[ks]
    jump = float(np.max(np.hypot(np.diff(gxx), np.diff(gyy))))
    bad = []
    if stepW > STEP_TOL or stepH > STEP_TOL:
        bad.append('A 框突变(宽%.0f%% 高%.0f%%)' % (stepW * 100, stepH * 100))
    if halfW > HALF_W_TOL or halfH > HALF_H_TOL:
        bad.append('B 前后半框差(宽%.0f%% 高%.0f%%)' % (halfW * 100, halfH * 100))
    if jump > JUMP_M:
        bad.append('C 地面跳%.2fm' % jump)
    rows.append(dict(sid=sid, tid=tid, n=len(ks), ang=ang(fa, fb), bad=bad,
                     stepW=stepW, stepH=stepH, halfW=halfW, halfH=halfH, jump=jump,
                     t0=ROWS[int(fidx[ks[0]])]['t'], t1=ROWS[int(fidx[ks[-1]])]['t'],
                     wa=wa, wb=wb, ha=ha, hb=hb))

rows.sort(key=lambda r: -r['ang'])
clean = [r for r in rows if not r['bad']]
dirty = [r for r in rows if r['bad']]
print('变体 %s：可对半切的段 %d 个；体检不通过 %d 个（%.0f%%）'
      % (VAR, len(rows), len(dirty), 100.0 * len(dirty) / max(1, len(rows))))
print('  体检不通过的段里，类内角 ≥ 30° 的有 %d 个'
      % sum(1 for r in dirty if r['ang'] >= 30))

print('\n=== 类内角最大的 12 个段（★ = 体检不通过，疑似追踪号错分而非同一人）===')
print('%-4s %-6s %8s %7s %-42s %s' % ('段', '追踪号', '类内角', '样本', '体检', '时间'))
for r in rows[:12]:
    print('%-4d #%-5d %7.1f° %7d %-42s %s–%s'
          % (r['sid'], r['tid'], r['ang'], r['n'],
             ('★ ' + '; '.join(r['bad'])) if r['bad'] else '通过',
             fmt(r['t0']), fmt(r['t1'])))

A_all = np.array([r['ang'] for r in rows])
A_cln = np.array([r['ang'] for r in clean])
q = lambda v, p: float(np.sort(v)[int(len(v) * p)]) if len(v) else float('nan')
print('\n=== 类内（同一人前后两半）分布 ===')
print('  全部段   n=%-4d 中位 %5.1f° p90 %5.1f° p95 %5.1f° 最大 %5.1f°'
      % (len(A_all), q(A_all, .5), q(A_all, .9), q(A_all, .95), A_all.max()))
print('  体检通过 n=%-4d 中位 %5.1f° p90 %5.1f° p95 %5.1f° 最大 %5.1f°'
      % (len(A_cln), q(A_cln, .5), q(A_cln, .9), q(A_cln, .95), A_cln.max()))

# ---------------- 类间（体检通过版） ----------------
FP = {}
for s in segs:
    ks = np.where(seg_of == s[0])[0]
    if len(ks) < 3:
        continue
    f = fp_of(ks, False)
    if f is not None:
        FP[s[0]] = f
bad_sid = {r['sid'] for r in dirty}

frame_g = {}
for k in range(len(ids)):
    frame_g.setdefault(int(fidx[k]), []).append((int(ids[k]), (gx[k], gy[k]), int(seg_of[k])))
pairs = set()
for f, lst in frame_g.items():
    for a in range(len(lst)):
        for b in range(a + 1, len(lst)):
            ia, ib = lst[a][0], lst[b][0]
            if ia == ib:
                continue
            if math.hypot(lst[a][1][0] - lst[b][1][0], lst[a][1][1] - lst[b][1][1]) > FAR_M:
                pairs.add((min(ia, ib), max(ia, ib)))
pairs = sorted(pairs)


def inter_angles(only_clean):
    out = []
    for (ia, ib) in pairs:
        sa = [s[0] for s in segs if s[1] == ia and s[0] in FP]
        sb = [s[0] for s in segs if s[1] == ib and s[0] in FP]
        if only_clean:
            sa = [x for x in sa if x not in bad_sid]
            sb = [y for y in sb if y not in bad_sid]
        for x in sa:
            for y in sb:
                out.append(ang(FP[x], FP[y]))
    return np.array(out)


B_all = inter_angles(False)
B_cln = inter_angles(True)
print('\n=== 类间（不同人）分布 ===')
print('  全部     n=%-4d 最小 %5.1f° p5 %5.1f° 中位 %5.1f°'
      % (len(B_all), B_all.min(), q(B_all, .05), q(B_all, .5)))
print('  只用体检通过的段 n=%-4d 最小 %5.1f° p5 %5.1f° 中位 %5.1f°'
      % (len(B_cln), B_cln.min(), q(B_cln, .05), q(B_cln, .5)))

print('\n=== ★ 干净口径下的分离度 ===')
print('  同一人最大 %.1f°   vs   不同人最小 %.1f°   → 间隔 %.1f°'
      % (A_cln.max(), B_cln.min(), B_cln.min() - A_cln.max()))
ov = float((A_cln > B_cln.min()).mean())
print('  同一人里超过「不同人最小角」的比例 %.1f%%' % (100 * ov))
best = (1e9, 0)
rng = np.random.default_rng(3)
A2 = rng.choice(A_cln, size=min(4000, len(A_cln)), replace=False)
B2 = rng.choice(B_cln, size=min(4000, len(B_cln)), replace=False)
for th in np.arange(5, 90, 1.0):
    e = (A2 > th).mean() + (B2 < th).mean()
    if e < best[0]:
        best = (e, th)
auc = float((B2[:, None] > A2[None, :]).mean() + 0.5 * (B2[:, None] == A2[None, :]).mean())
print('  AUC %.3f   最佳阈值 %.0f°   错误率 %.2f%%' % (auc, best[1], best[0] * 50))
