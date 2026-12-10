# -*- coding: utf-8 -*-
"""只读：26.87~27.40 那 17 帧，第一/第二步只给出一个框（两个人几乎重合在同一位置）。
问：把这个框的裁图分别送 256 / 640，模型能不能吐出两个候选、把一个框拆成两个人？
只跑推理，不写任何生产文件。
"""
import json

import cv2
import numpy as np

import pose_exp as P

W, H, FPS = P.W, P.H, P.FPS
VID_W, VID_H = P.VID_W, P.VID_H
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
names, gts = GT['names'], GT['frames']
FRAMES = [807, 810, 813, 818, 821]   # 26.90 / 27.00 / 27.10 / 27.27 / 27.37


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def gt_list(fi):
    return [([d['bbox'][0] * W, d['bbox'][1] * H, d['bbox'][2] * W, d['bbox'][3] * H], names[d['who']])
            for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]


def owner(b, gl):
    j = max(range(len(gl)), key=lambda k: iou(b, gl[k][0]))
    return gl[j][1], round(iou(b, gl[j][0]), 2)


pose640 = P.YoloPose(P.ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')
pose320 = P.YoloPose(P.ROOT / 'models/yolov8n-pose-320.onnx', 320, 'GPU')
pose256 = P.YoloPose(P.ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')

cap = cv2.VideoCapture(P.VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAMES[0])
sx, sy = VID_W / W, VID_H / H
for fi in FRAMES:
    ok, fr = cap.read()
    if not ok:
        break
    cur = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    gl = gt_list(cur)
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
        base.append({'bbox': wb, 'score': s})
    # 挑「第三个人」那个框：分数最低的那个（cici/吴）
    base.sort(key=lambda z: z['score'])
    tb = base[0]['bbox']
    print('%.2fs（帧 %d）第三步框 %s 分 %.2f  人工框：%s' %
          (cur / FPS, cur, [round(v, 1) for v in tb], base[0]['score'],
           [(n, round(bb[3] - bb[1], 0)) for bb, n in gl]))
    for input_sz, net in ((256, pose256), (320, pose320), (640, pose640)):
        for exp in (1.25, 1.6):
            cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
            side = max(tb[2] - tb[0], tb[3] - tb[1]) * exp
            X, Y, S = cx * sx, cy * sy, side * sx
            x1 = int(max(0, X - S / 2)); y1 = int(max(0, Y - S / 2))
            x2 = int(min(VID_W, X + S / 2)); y2 = int(min(VID_H, Y + S / 2))
            c = fr[y1:y2, x1:x2]
            its, _ = net.infer(c)
            out = []
            for z in its:
                nb = [(z[0][0] + x1) / sx, (z[0][1] + y1) / sy, (z[0][2] + x1) / sx, (z[0][3] + y1) / sy]
                out.append((owner(nb, gl), round(z[1], 2), int(sum(1 for q in z[2] if q[2] >= 0.4))))
            out.sort(key=lambda t: -t[1])
            print('    输入 %3d 裁图 x%.2f：候选 %d → %s' % (input_sz, exp, len(its), out[:4]))
cap.release()
