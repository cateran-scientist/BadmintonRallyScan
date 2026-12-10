# -*- coding: utf-8 -*-
"""只读诊断 v2：量化「色度掩膜吃进背景」的程度，以及收窄线宽的收益。

v1 的坑：背景环 = 掩膜膨胀 − 掩膜自身，相邻段（躯干0/1/2、同一肢体的三小段）衣服同色，
        于是「掩膜≈环」几乎恒成立，指标失效（躯干 96%）。
v2 修正：先算该人**全部段掩膜的并集** U（人体覆盖），背景环取 U 外侧 1r~3r 的带状区，
        并剔除同帧其它人的覆盖；再逐段统计「与背景同色」的像素份额。

产出（每档线宽）：
  · 背景占比 = 段内像素与背景环中位色度距离 < BG_THR 的份额
  · 核心与背景色差 = 腐蚀掉半线宽后核心区中位色 与 背景环中位色 的距离（无阈值）
  · 按段类型、按框宽分桶
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = sys.argv[1] if len(sys.argv) > 1 else 'ylp640_256'
LIMIT_FRAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 5100
STEP = 6                  # 每 6 帧取 1 帧（0.2 s 间隔），全片约 850 个采样帧
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
BG_THR = 10.0

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16

LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_R, ANK_L, ANK_R, 3)]


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def seg_masks(e, x0, y0, w, h, ratio):
    """与 _t_chroma_agg.seg_masks 同构，只有线宽系数 ratio 可调。"""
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
    r = max(2, int(round(bw * ratio)))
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
    rf = max(2, int(round(bw * ratio * 0.66)))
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
        rr = max(3, int(round(bh * 0.06 * ratio / 0.09)))
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (cx, cy), rr, 1, -1)
        mb = m.astype(bool)
        yy = np.arange(h)[:, None]
        out['head0'] = mb & (yy < cy)
        out['head1'] = mb & (yy >= cy)
    return (out or None), r, bw


def ell(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


TR = json.load(open(ROOT / ('_t_tracks_new_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']
RATIOS = [0.09, 0.045]
rec = {r: {} for r in RATIOS}     # ratio -> 段名 -> [(bw, area, bg_frac, core_bg, ring_area)]

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
n = 0
used = 0
while n < min(len(ROWS), LIMIT_FRAMES):
    ok, fr = cap.read()
    if not ok:
        break
    row = ROWS[n]
    n += 1
    if n % 500 == 0:
        print('  ..帧', n, flush=True)
    if (n % STEP) or not row['dets']:
        continue
    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
    H, W = lab.shape[:2]
    dets = [e for e in row['dets'] if e.get('bbox') and len(e['bbox']) >= 4]
    for e in dets:
        bb = e['bbox']
        bwpx = (bb[2] - bb[0]) * W
        # 裁图留足外圈给背景环
        padx = max(0.06, 3.5 * 0.09 * bwpx / W + 0.02)
        pady = max(0.06, 3.5 * 0.09 * (bb[3] - bb[1]) * H / H + 0.02)
        x0 = max(0, int((bb[0] - padx) * W)); x1 = min(W, int((bb[2] + padx) * W) + 1)
        y0 = max(0, int((bb[1] - pady) * H)); y1 = min(H, int((bb[3] + pady) * H) + 1)
        if x1 - x0 < 8 or y1 - y0 < 16:
            continue
        ab = lab[y0:y1, x0:x1, 1:3].astype(np.float32) - 128.0
        ch, cw = ab.shape[:2]
        # 参考线宽（现行 0.09 档）：背景环与人体并集都用它，三档共用，保证跨档可比
        ref = seg_masks(e, x0, y0, cw, ch, 0.09)
        if not ref:
            continue
        r_ref = ref[1]
        U = np.zeros((ch, cw), np.uint8)
        for m in ref[0].values():
            U |= m.astype(np.uint8)
        OTH = np.zeros((ch, cw), np.uint8)
        for e2 in dets:
            if e2 is e:
                continue
            g2 = seg_masks(e2, x0, y0, cw, ch, 0.09)
            if not g2:
                continue
            for m in g2[0].values():
                OTH |= m.astype(np.uint8)
        band = (cv2.dilate(U, ell(3 * r_ref)) > 0) & ~(cv2.dilate(U, ell(r_ref)) > 0)
        band &= ~(OTH > 0)
        if band.sum() < 20:
            continue
        bg = np.median(ab[band], axis=0)
        for ratio in RATIOS:
            got = seg_masks(e, x0, y0, cw, ch, ratio)
            if not got:
                continue
            mf, r, bw = got
            for name, m in mf.items():
                area = int(m.sum())
                if area < 8:
                    continue
                px = ab[m]
                d = np.hypot(px[:, 0] - bg[0], px[:, 1] - bg[1])
                bg_frac = float((d < BG_THR).mean())
                # 自适应核心：尽量腐蚀到只剩 30% 面积，但至少留 8 像素
                core = None
                for k in range(r, 0, -1):
                    c = cv2.erode(m.astype(np.uint8), ell(k)) > 0
                    if c.sum() >= max(8, 0.30 * area):
                        core = c
                        break
                if core is None:
                    core = m
                c = np.median(ab[core], axis=0)
                core_bg = float(np.hypot(c[0] - bg[0], c[1] - bg[1]))
                rec[ratio].setdefault(name, []).append((bw, area, bg_frac, core_bg, int(band.sum())))
        used += 1
cap.release()
print('变体 %s  帧 %d  人-帧 %d' % (VAR, n, used))

GROUP = [('躯干', ('torso',)), ('上臂', ('uarm',)), ('前臂', ('farm',)),
         ('大腿', ('thigh',)), ('小腿', ('shin',)), ('脚', ('foot',)), ('头', ('head',))]


def bucket(bw):
    return '远<60px' if bw < 60 else ('中60-100' if bw < 100 else '近>100')


out = []
for ratio in RATIOS:
    out.append('')
    out.append('==== 线宽系数 %.3f（线宽 = 框宽×%.1f%%） ====' % (ratio, ratio * 200))
    for gname, pre in GROUP:
        rows = []
        for name, lst in rec[ratio].items():
            if name.startswith(pre):
                rows += lst
        if not rows:
            continue
        a = np.array(rows, float)
        ok = a[:, 3] >= 0
        out.append('%-4s 样本%6d 面积中位%5.0f 背景占比 中位%5.1f%% 90分位%5.1f%% '
                   '核心-背景色差中位%5.1f 「核心≈背景」%5.1f%%'
                   % (gname, len(a), np.median(a[:, 1]), 100 * np.median(a[:, 2]),
                      100 * np.percentile(a[:, 2], 90),
                      np.median(a[ok, 3]) if ok.any() else -1,
                      100 * float((a[ok, 3] < BG_THR).mean()) if ok.any() else 0))
    allr = []
    for lst in rec[ratio].values():
        allr += lst
    a = np.array(allr, float)
    ok = a[:, 3] >= 0
    line = []
    for b in ('远<60px', '中60-100', '近>100'):
        sel = np.array([bucket(v) == b for v in a[:, 0]]) & ok
        if sel.sum():
            line.append('%s 背景占比中位%.1f%% / 核心≈背景%.1f%% (n=%d)'
                        % (b, 100 * np.median(a[sel, 2]),
                           100 * float((a[sel, 3] < BG_THR).mean()), sel.sum()))
    out.append('  按框宽：' + ' ； '.join(line))

open(ROOT / '_t_mask_bg.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('\n'.join(out))
