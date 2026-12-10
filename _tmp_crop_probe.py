# -*- coding: utf-8 -*-
"""只读探测：两人框重合的帧上，现在的「每个第一步框单独裁图 256」到底会不会挑错人。
对每个第一步框的裁图，记录第二步输出了几个候选、选中的那个和这个框本身的交并比。
再对照：把这一帧所有人并成一个大框送 640 一次，能出几个候选、各自落在谁身上。
"""
import json
import math
import time

import cv2
import numpy as np

import pose_exp as P

T_SEGS = [(16.6, 18.4), (24.0, 24.8), (26.1, 27.5)]
W, H, FPS, VID_W, VID_H = P.W, P.H, P.FPS, P.VID_W, P.VID_H


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


print('court', bool(P.COURT), 'det', P.DET[0], 'homography', P.HGROUND is not None, flush=True)
pose640 = P.YoloPose(P.ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')
pose256 = P.YoloPose(P.ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')

cap = cv2.VideoCapture(P.VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, T_SEGS[0][0] * 1000.0)
out = []
n_A_multi = 0          # A 路径：裁图里出现 >=2 个候选的次数
n_A_misself = 0        # A 路径：选中的候选与自己这个框 IoU < 0.2（挑到别人了）
n_A_calls = 0
n_B_multi = 0          # B 路径：大框里出现 >=2 个候选
n_B_calls = 0
n_frames = 0
for seg in T_SEGS:
    t = seg[0]
    while t < seg[1]:
        ok, fr = cap.read()
        if not ok:
            break
        t = seg[0] + (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - seg[0])
        fi = int(round(t * FPS))
        small = P.to_640(fr)
        x0 = y0 = 0
        sub = small
        if P.DET[0]:
            a0, b0, a1, b1 = [int(v) for v in P.DET[0]]
            a0, b0 = max(0, a0), max(0, b0)
            a1, b1 = min(W, a1), min(H, b1)
            if a1 - a0 >= 32 and b1 - b0 >= 32:
                sub = small[b0:b1, a0:a1].copy()
            else:
                a0 = b0 = 0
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
        if not base:
            n_frames += 1
            continue
        n_frames += 1

        def crop_of(b, expand=1.25):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            side = max(b[2] - b[0], b[3] - b[1]) * expand
            sx, sy = VID_W / W, VID_H / H
            X, Y, S = cx * sx, cy * sy, side * sx
            x1 = int(max(0, X - S / 2)); y1 = int(max(0, Y - S / 2))
            x2 = int(min(VID_W, X + S / 2)); y2 = int(min(VID_H, Y + S / 2))
            return fr[y1:y2, x1:x2], x1, y1

        # A：现役做法，每个第一步框各裁一张 256
        recs = []
        for p in base:
            c, cx, cy = crop_of(p['bbox'])
            its, _ = pose256.infer(c)
            n_A_calls += 1
            if len(its) >= 2:
                n_A_multi += 1
            if not its:
                recs.append(('miss', 0, 0.0))
                continue
            cw = c.shape[1]
            best = max(its, key=lambda z: z[1] - 0.002 * (
                abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
            sx, sy = VID_W / W, VID_H / H
            nb = [(best[0][0] + cx) / sx, (best[0][1] + cy) / sy,
                  (best[0][2] + cx) / sx, (best[0][3] + cy) / sy]
            v = iou(nb, p['bbox'])
            if v < 0.2:
                n_A_misself += 1
            recs.append(('ok', len(its), round(v, 3)))

        # 这一帧的框对里最大交并比
        maxiou = 0.0
        for i in range(len(base)):
            for j in range(i + 1, len(base)):
                maxiou = max(maxiou, iou(base[i]['bbox'], base[j]['bbox']))

        # B：并集大框一次 640（只在这一帧确有重合时跑）
        br = None
        if maxiou >= 0.2:
            xs0 = min(p['bbox'][0] for p in base); ys0 = min(p['bbox'][1] for p in base)
            xs1 = max(p['bbox'][2] for p in base); ys1 = max(p['bbox'][3] for p in base)
            c, cx, cy = crop_of([xs0, ys0, xs1, ys1], expand=1.1)
            its, _ = pose640.infer(c)
            n_B_calls += 1
            if len(its) >= 2:
                n_B_multi += 1
            sx, sy = VID_W / W, VID_H / H
            got = [[(z[0][0] + cx) / sx, (z[0][1] + cy) / sy,
                    (z[0][2] + cx) / sx, (z[0][3] + cy) / sy] for z in its]
            br = (len(its), [round(max(iou(g, p['bbox']) for p in base), 3) for g in got])
        out.append({'t': round(fi / FPS, 2), 'n': len(base), 'maxiou': round(maxiou, 3),
                    'A': recs, 'B': br})
        if fi % 15 == 0:
            print('t=%.2f n=%d maxiou=%.2f A=%s B=%s' % (fi / FPS, len(base), maxiou, recs, br), flush=True)

cap.release()
print('\n帧数 %d  A 调用 %d 次  其中裁图里 >=2 个候选 %d 次 (%.1f%%)  选中框与源框 IoU<0.2 %d 次 (%.1f%%)'
      % (n_frames, n_A_calls, n_A_multi, 100.0 * n_A_multi / max(1, n_A_calls),
         n_A_misself, 100.0 * n_A_misself / max(1, n_A_calls)))
print('B 调用 %d 次  其中 >=2 个候选 %d 次 (%.1f%%)'
      % (n_B_calls, n_B_multi, 100.0 * n_B_multi / max(1, n_B_calls)))
with open('P:/tracknet/_tmp_crop_probe_out.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print('saved _tmp_crop_probe_out.json')
