# -*- coding: utf-8 -*-
"""色度指纹 · 原始像素统计缓存（人标真值版，2026-12-09）

目的：只解一次视频，把「每个检测 × 34 段」的多种颜色估计量都算出来存盘，
之后所有口径 A/B（估计器 / 聚合 / 距离）都在缓存上跑，不再碰视频。

★ 掩膜几何完全照抄生产口径（`_t_chroma_agg.py` 的 seg_masks）：
  线宽 = 框宽 × 9%，脚 = 框宽 × 6%，头圆半径 = 框高 × 6%，关键点置信度门 0.30。
  本脚本**只多算几种颜色估计量**，不改掩膜。

每段存：
  cnt      像素数
  mean     (a,b) 算术均值        ← 现行口径
  med      (a,b) 逐轴中位
  m6/m14   (a,b) 均值漂移众数（半径 6 / 14，从 med 出发迭代）
  f6/f14   落在众数半径内的像素占比（质量指标）
  conf     该段依赖关键点的最小置信度（生产权重）
每个检测另存：本地背景环的 (a,b) 均值与像素数（环 = 人体掩膜并集之外、扩张框内，剔除他人框）

只读输入（annot.mp4 / pose_tracks / identity_labels），只新增一个缓存文件。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
PAD = 0.06
OUT = ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR)

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16

LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]
FOOT = [('foot', ANK_L, ANK_R, 2)]

NAMES = ['torso%d' % j for j in range(4)]
for base, _, _, _, _, n in LIMB:
    for side in ('L', 'R'):
        for j in range(n):
            NAMES.append('%s%s%d' % (base, side, j))
for base, _, _, n in FOOT:
    for side in ('L', 'R'):
        for j in range(n):
            NAMES.append('%s%s%d' % (base, side, j))
NAMES += ['head0', 'head1']
NS = len(NAMES)

SEG_KP = {}
for j in range(4):
    SEG_KP['torso%d' % j] = (SHO_L, SHO_R, HIP_L, HIP_R)
for base, aL, bL, aR, bR, n in LIMB:
    for side, a, b in (('L', aL, bL), ('R', aR, bR)):
        for j in range(n):
            SEG_KP['%s%s%d' % (base, side, j)] = (a, b)
for side, a in (('L', ANK_L), ('R', ANK_R)):
    for j in range(2):
        SEG_KP['foot%s%d' % (side, j)] = (a,)
for j in range(2):
    SEG_KP['head%d' % j] = (NOSE, EYE_L, EYE_R, EAR_L, EAR_R)


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def seg_masks(e, x0, y0, w, h):
    """生产口径的掩膜（照抄 `_t_chroma_agg.py`，未改动）。"""
    kp = e.get('kpts') or []
    bb = e.get('bbox')
    if len(kp) < 17 or not bb or len(bb) < 4:
        return None
    bw = (bb[2] - bb[0]) * VW
    bh = (bb[3] - bb[1]) * VH
    if bw < 8 or bh < 20:
        return None
    P = {}
    for i in range(17):
        if kp[i][2] >= MIN_CONF:
            P[i] = (kp[i][0] * VW - x0, kp[i][1] * VH - y0)
    out = {}
    r = max(3, int(round(bw * 0.09)))
    if all(i in P for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            poly = np.array([lerp(P[SHO_L], P[HIP_L], t0), lerp(P[SHO_R], P[HIP_R], t0),
                             lerp(P[SHO_R], P[HIP_R], t1), lerp(P[SHO_L], P[HIP_L], t1)],
                            np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly], 1)
            out['torso%d' % j] = m.astype(bool)
    for base, aL, bL, aR, bR, n in LIMB:
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            if a not in P or b not in P:
                continue
            for j in range(n):
                p0 = lerp(P[a], P[b], j / float(n))
                p1 = lerp(P[a], P[b], (j + 1) / float(n))
                m = np.zeros((h, w), np.uint8)
                cv2.line(m, (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))), 1, thickness=2 * r)
                out['%s%s%d' % (base, side, j)] = m.astype(bool)
    rf = max(3, int(round(bw * 0.06)))
    ybot = bb[3] * VH - y0
    for side, a in (('L', ANK_L), ('R', ANK_R)):
        if a not in P:
            continue
        ax, ay = P[a]
        for j, (ya, yb) in enumerate(((ay - 1.3 * rf, ay), (ay, min(ay + 1.8 * rf, ybot)))):
            xa, xb = int(round(ax - rf)), int(round(ax + rf))
            ya2, yb2 = int(round(ya)), int(round(yb))
            if xb - xa < 2 or yb2 - ya2 < 2:
                continue
            m = np.zeros((h, w), np.uint8)
            m[max(0, ya2):max(0, yb2), max(0, xa):max(0, xb)] = 1
            out['foot%s%d' % (side, j)] = m.astype(bool)
    hp = [P[i] for i in (NOSE, EYE_L, EYE_R, EAR_L, EAR_R) if i in P]
    if hp:
        cx = int(np.mean([p[0] for p in hp])); cy = int(np.mean([p[1] for p in hp]))
        rr = max(4, int(round(bh * 0.06)))
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (cx, cy), rr, 1, -1)
        mb = m.astype(bool)
        yy = np.arange(h)[:, None]
        out['head0'] = mb & (yy < cy)
        out['head1'] = mb & (yy >= cy)
    return out or None


def mode_shift(a, b, c, r, iters=4, min_px=5):
    """从 c 出发的均值漂移众数；返回 (众数, 半径内占比)。"""
    for _ in range(iters):
        d = np.hypot(a - c[0], b - c[1])
        sel = d <= r
        n = int(sel.sum())
        if n < min_px:
            return c, n / max(1, len(a))
        c2 = np.array([a[sel].mean(), b[sel].mean()], np.float32)
        if np.hypot(*(c2 - c)) < 1e-3:
            c = c2
            break
        c = c2
    d = np.hypot(a - c[0], b - c[1])
    return c, float((d <= r).mean())


# ---------------- 人标：帧 → (追踪号, 段索引, who) ----------------
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
ASSIGN = {int(k): v for k, v in LB['assign'].items()}
SEG_OF_FRAME = {}          # id -> {(f0,f1): (idx, who)}
for tid, segs in ASSIGN.items():
    SEG_OF_FRAME[tid] = [(s['f0'], s['f1'], i, s['who']) for i, s in enumerate(segs)]


def who_of(tid, f):
    for (f0, f1, i, who) in SEG_OF_FRAME.get(tid, []):
        if f0 <= f <= f1:
            return i, who, f0, f1
    return None


PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']
print('追踪 %d 帧 / %d 检测 / %d 号；人标 %d 号 %d 人'
      % (len(ROWS), PT['n_det'], PT['n_ids'], len(ASSIGN), len(LB['names'])))

# 预筛：每帧要处理的检测（只保留有人标且 who>=0 的）
per_frame = []
for n, r in enumerate(ROWS):
    lst = []
    for e in r['dets']:
        w = who_of(e['id'], n)
        if w is None or w[1] < 0:
            continue
        lst.append((e, w[0], w[1], w[2], w[3]))
    per_frame.append(lst)
kept = sum(len(x) for x in per_frame)
print('进真值集的检测 %d（占 %.1f%%）' % (kept, 100.0 * kept / PT['n_det']))

if OUT.exists() and '--force' not in sys.argv:
    print('缓存已存在：', OUT.name)
    sys.exit(0)

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
META = []      # frame, id, segidx, who, f0, f1, bw, bh, kpmin, kpmean
MEAN = []; MED = []; M6 = []; M14 = []; F6 = []; F14 = []; CNT = []; CONF = []
BG = []; BGN = []

n = 0
while n < len(ROWS):
    ok, fr = cap.read()
    if not ok:
        break
    lst = per_frame[n]
    if lst:
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        H, W = lab.shape[:2]
        # 全帧所有检测的框（用于背景环剔除他人）
        allbb = []
        for e in ROWS[n]['dets']:
            bb = e.get('bbox')
            if bb and len(bb) >= 4:
                allbb.append((bb, e.get('id')))
        for (e, segi, who, f0, f1) in lst:
            bb = e.get('bbox')
            if not bb or len(bb) < 4:
                continue
            x0 = max(0, int((bb[0] - PAD) * W)); x1 = min(W, int((bb[2] + PAD) * W) + 1)
            y0 = max(0, int((bb[1] - PAD) * H)); y1 = min(H, int((bb[3] + PAD) * H) + 1)
            if x1 - x0 < 8 or y1 - y0 < 16:
                continue
            crop = lab[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            mf = seg_masks(e, x0, y0, cw, ch)
            if not mf:
                continue
            kp = e['kpts']
            conf = [float(kp[i][2]) for i in range(17)]
            st_mean = np.zeros((NS, 2), np.float32)
            st_med = np.zeros((NS, 2), np.float32)
            st_m6 = np.zeros((NS, 2), np.float32)
            st_m14 = np.zeros((NS, 2), np.float32)
            st_f6 = np.zeros(NS, np.float32)
            st_f14 = np.zeros(NS, np.float32)
            st_cnt = np.zeros(NS, np.int32)
            st_conf = np.zeros(NS, np.float32)
            for j, nm in enumerate(NAMES):
                m = mf.get(nm)
                if m is None:
                    continue
                sel = m
                cnt = int(sel.sum())
                if cnt < 8:
                    continue
                px = crop[sel][:, 1:3].astype(np.float32) - 128.0
                a, b = px[:, 0], px[:, 1]
                mu = np.array([a.mean(), b.mean()], np.float32)
                md = np.array([np.median(a), np.median(b)], np.float32)
                m6, fr6 = mode_shift(a, b, md.copy(), 6.0)
                m14, fr14 = mode_shift(a, b, md.copy(), 14.0)
                st_mean[j] = mu; st_med[j] = md
                st_m6[j] = m6; st_m14[j] = m14
                st_f6[j] = fr6; st_f14[j] = fr14
                st_cnt[j] = cnt
                need = SEG_KP[nm]
                c = min(conf[i] for i in need)
                st_conf[j] = c if c >= MIN_CONF else 0.0
            if st_cnt.sum() <= 0:
                continue
            # ---- 本地背景环 ----
            union = np.zeros((ch, cw), bool)
            for m in mf.values():
                union |= m
            rw = max(3, int(round((bb[2] - bb[0]) * VW * 0.05)))
            dil = cv2.dilate(union.astype(np.uint8), np.ones((2 * rw + 1, 2 * rw + 1), np.uint8), 1) > 0
            ring = dil & (~union)
            for (obb, oid) in allbb:
                if oid == e.get('id'):
                    continue
                ox0 = int((obb[0] - PAD) * W) - x0; ox1 = int((obb[2] + PAD) * W) + 1 - x0
                oy0 = int((obb[1] - PAD) * H) - y0; oy1 = int((obb[3] + PAD) * H) + 1 - y0
                ring[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = False
            bgn = int(ring.sum())
            if bgn >= 30:
                bp = crop[ring][:, 1:3].astype(np.float32) - 128.0
                bg = np.array([np.median(bp[:, 0]), np.median(bp[:, 1])], np.float32)
            else:
                bg = np.zeros(2, np.float32)
            META.append([n, e['id'], segi, who, f0, f1,
                         (bb[2] - bb[0]) * VW, (bb[3] - bb[1]) * VH,
                         min(conf), float(np.mean(conf))])
            MEAN.append(st_mean); MED.append(st_med); M6.append(st_m6); M14.append(st_m14)
            F6.append(st_f6); F14.append(st_f14); CNT.append(st_cnt); CONF.append(st_conf)
            BG.append(bg); BGN.append([bgn])
    n += 1
    if n % 500 == 0:
        print('  %d / %d 帧（样本 %d）' % (n, len(ROWS), len(META)), flush=True)
cap.release()

np.savez(OUT,
         meta=np.array(META, np.float64),
         mean=np.stack(MEAN), med=np.stack(MED), m6=np.stack(M6), m14=np.stack(M14),
         f6=np.stack(F6), f14=np.stack(F14), cnt=np.stack(CNT), conf=np.stack(CONF),
         bg=np.stack(BG), bgn=np.array(BGN, np.float64),
         names=np.array(NAMES))
print('已写', OUT.name, ' 样本', len(META))
