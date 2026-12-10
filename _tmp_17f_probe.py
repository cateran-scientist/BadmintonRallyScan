# -*- coding: utf-8 -*-
"""只读：专看 0:26.75~0:27.50 这 23 帧（用户说的「17 帧两人骨架融合」窗口）。
逐帧列出：第一步框、两两包含度、256 逐框结果、成对并集 640 结果。
不写任何生产文件。
"""
import json
import math

import cv2
import numpy as np

import pose_exp as P

W, H, FPS = P.W, P.H, P.FPS
VID_W, VID_H = P.VID_W, P.VID_H
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
names, gts = GT['names'], GT['frames']
T0, T1 = 26.75, 27.50


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def cont(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    m = min(aa, bb)
    return inter / m if m > 0 else 0.0


def gt_list(fi):
    if fi < 0 or fi >= len(gts):
        return []
    return [([d['bbox'][0] * W, d['bbox'][1] * H, d['bbox'][2] * W, d['bbox'][3] * H], names[d['who']])
            for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]


def owner(b, gl):
    if not gl:
        return '-', 0.0
    j = max(range(len(gl)), key=lambda k: iou(b, gl[k][0]))
    return gl[j][1], iou(b, gl[j][0])


def kpok(kp, thr=0.4):
    return sum(1 for q in kp if q[2] >= thr)


pose640 = P.YoloPose(P.ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')
pose256 = P.YoloPose(P.ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')

cap = cv2.VideoCapture(P.VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, T0 * 1000.0)
sx, sy = VID_W / W, VID_H / H
_rows = []
while True:
    pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    if pos >= T1:
        break
    ok, fr = cap.read()
    if not ok:
        break
    pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    fi = int(round(pos * FPS))
    small = P.to_640(fr)
    a0 = b0 = 0
    sub = small
    if P.DET[0]:
        x0, y0, x1, y1 = [int(v) for v in P.DET[0]]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 >= 32 and y1 - y0 >= 32:
            sub = small[y0:y1, x0:x1].copy()
            a0, b0 = x0, y0
    if P.DET[1] is not None and len(P.DET[1]) >= 3:
        m = np.zeros(sub.shape[:2], np.uint8)
        q = np.round(np.asarray(P.DET[1], np.float32) - np.float32([a0, b0])).astype(np.int32)
        cv2.fillPoly(m, [q], 255)
        sub[m == 0] = 114
    items, _ = pose640.infer(sub)
    base = []
    for b, s, kp in items:
        wb = [b[0] + a0, b[1] + b0, b[2] + a0, b[3] + b0]
        if wb[3] < H * 0.28:
            continue
        base.append({'bbox': wb, 'score': s, 'kpts': kp})

    def crop_of(b, expand=1.25):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        side = max(b[2] - b[0], b[3] - b[1]) * expand
        X, Y, S = cx * sx, cy * sy, side * sx
        x1 = int(max(0, X - S / 2)); y1 = int(max(0, Y - S / 2))
        x2 = int(min(VID_W, X + S / 2)); y2 = int(min(VID_H, Y + S / 2))
        return fr[y1:y2, x1:x2], x1, y1

    def one_256(b):
        c, cx, cy = crop_of(b)
        its, _ = pose256.infer(c)
        if not its:
            return None
        cw = c.shape[1]
        best = max(its, key=lambda z: z[1] - 0.002 * (
            abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
        nb = [(best[0][0] + cx) / sx, (best[0][1] + cy) / sy,
              (best[0][2] + cx) / sx, (best[0][3] + cy) / sy]
        kp = [[(q[0] + cx) / VID_W, (q[1] + cy) / VID_H, q[2]] for q in best[2]]
        return {'bbox': nb, 'n': len(its), 'kpok': kpok(kp)}

    gl = gt_list(fi)
    rec = {'t': round(fi / FPS, 2), 'nbase': len(base), 'who': [], 'pair': None}
    for b in base:
        w, v = owner(b['bbox'], gl)
        rec['who'].append((w, round(v, 2)))

    # 找「一个框里两人重合」的框对：包含度 >= 0.2
    best_pair = None
    for i in range(len(base)):
        for j in range(i + 1, len(base)):
            c = cont(base[i]['bbox'], base[j]['bbox'])
            if c >= 0.20 and (best_pair is None or c > best_pair[0]):
                best_pair = (c, i, j)
    if best_pair:
        c, i, j = best_pair
        bi, bj = base[i]['bbox'], base[j]['bbox']
        a1, a2 = one_256(bi), one_256(bj)
        ub = [min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3])]
        c2, cx, cy = crop_of(ub, expand=1.06)
        its, _ = pose640.infer(c2)
        got = []
        for z in its:
            nb = [(z[0][0] + cx) / sx, (z[0][1] + cy) / sy, (z[0][2] + cx) / sx, (z[0][3] + cy) / sy]
            w, v = owner(nb, gl)
            got.append((w, round(v, 2), kpok(z[2])))
        rec['pair'] = {'cont': round(c, 3), 'i': i, 'j': j,
                       'who': (rec['who'][i], rec['who'][j]),
                       'n256': (a1['n'] if a1 else -1, a2['n'] if a2 else -1),
                       'k256': (a1['kpok'] if a1 else -1, a2['kpok'] if a2 else -1),
                       'n640': len(got), 'got': got}
    _rows.append(rec)
cap.release()

print('窗口 %.2f~%.2f 共 %d 帧' % (T0, T1, len(_rows)))
for r in _rows:
    p = r['pair']
    if p:
        print('%.2fs 第一步 %d 框 %s | 包含度 %.2f 的框对：左=%s 右=%s' %
              (r['t'], r['nbase'], r['who'], p['cont'], p['who'][0], p['who'][1]))
        print('        256：各自候选 %s，kp>=0.4 %s' % (p['n256'], p['k256']))
        print('        640 并集：候选 %d → %s' % (p['n640'], p['got']))
    else:
        print('%.2fs 第一步 %d 框 %s | 无包含度>=0.2 的框对（不会触发并集）' % (r['t'], r['nbase'], r['who']))
