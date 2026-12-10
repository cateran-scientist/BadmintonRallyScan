# -*- coding: utf-8 -*-
"""把指定追踪号的一条轨迹段切成前后两半，各出 N 张带掩膜涂色的裁图，人工核对是否同一人。

用法：venv/Scripts/python.exe _t_seg_show.py <变体> <追踪号> [每半张数]
只读。
"""
import json
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = sys.argv[1] if len(sys.argv) > 1 else 'ylp640_256'
TID = int(sys.argv[2]) if len(sys.argv) > 2 else 1
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 4
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30

TR = json.load(open(ROOT / ('_t_tracks_new_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]

NAMES = ['torso%d' % j for j in range(4)]
for base, _, _, _, _, n in LIMB:
    for side in ('L', 'R'):
        for j in range(n):
            NAMES.append('%s%s%d' % (base, side, j))
for side in ('L', 'R'):
    for j in range(2):
        NAMES.append('foot%s%d' % (side, j))
NAMES += ['head0', 'head1']


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def seg_masks(e, x0, y0, w, h):
    kp = e.get('kpts') or []
    bb = e.get('bbox')
    if len(kp) < 17 or not bb or len(bb) < 4:
        return None
    bw = (bb[2] - bb[0]) * VW
    bh = (bb[3] - bb[1]) * VH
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


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


# 该追踪号的全部帧
seq = []
for f, r in enumerate(ROWS):
    for e in r['dets']:
        if e['id'] == TID:
            seq.append((f, r['t'], e))
print('#%d 共 %d 帧  %s – %s' % (TID, len(seq), fmt(seq[0][1]), fmt(seq[-1][1])))
mid = len(seq) // 2
pick = []
for part, tag in ((seq[:mid], 'A'), (seq[mid:], 'B')):
    step = max(1, len(part) // NT)
    for j in range(NT):
        pick.append((tag, part[min(len(part) - 1, j * step)]))
want = {p[1][0] for p in pick}

FR = {}
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
n = 0
mx = max(want)
while True:
    ok, fr = cap.read()
    if not ok or n > mx:
        break
    if n in want:
        FR[n] = fr
    n += 1
cap.release()
print('解码 %d 帧' % len(FR))

TILE_H = 400
out = {}


def lab2bgr(L, a, b):
    px = np.array([[[L, a + 128.0, b + 128.0]]], np.uint8)
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


for tag in ('A', 'B'):
    tiles = []
    for tg, (f, t, e) in pick:
        if tg != tag:
            continue
        fr = FR.get(f)
        if fr is None:
            continue
        bb = e['bbox']
        H, W = fr.shape[:2]
        pw = (bb[2] - bb[0]) * 0.35
        ph = (bb[3] - bb[1]) * 0.12
        x0 = max(0, int((bb[0] - pw) * W)); x1 = min(W, int((bb[2] + pw) * W) + 1)
        y0 = max(0, int((bb[1] - ph) * H)); y1 = min(H, int((bb[3] + ph) * H) + 1)
        crop = fr[y0:y1, x0:x1].copy()
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        mf = seg_masks(e, x0, y0, x1 - x0, y1 - y0)
        if mf:
            tint = crop.copy()
            for nm in NAMES:
                m = mf.get(nm)
                if m is None or m.sum() < 8:
                    continue
                L = float(lab[m][:, 0].mean())
                ab = lab[m][:, 1:3].astype(np.float32).mean(axis=0)
                tint[m] = lab2bgr(L, float(ab[0]) - 128.0, float(ab[1]) - 128.0)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(crop, cnts, -1, (0, 0, 0), 1)
            crop = cv2.addWeighted(tint, 0.5, crop, 0.5, 0)
        s = TILE_H / crop.shape[0]
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), TILE_H))
        cv2.putText(crop, '#%d %s %s' % (TID, tag, fmt(t)), (4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(crop)
    strip = np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                       for t in tiles])
    p = ROOT / '.screenshots' / ('seg_%s_%d_%s.png' % (VAR, TID, tag))
    p.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(p), strip)
    print('已写', p.name)
