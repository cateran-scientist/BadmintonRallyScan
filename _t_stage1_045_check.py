# -*- coding: utf-8 -*-
"""补量：流水线 0.45 那层真正删掉的 4 个框，骨架是否与同帧留下的框重合。

上一版探针把 0.45 那层记错了对象（`tri` 复制了元组，`id()` 对不上），
所以那 4 个框从来没被送进第二步。这里单独补。
"""
import json
import cv2
from pathlib import Path

import pose_exp as P

ROOT = Path(__file__).resolve().parent
W, H = P.W, P.H
VID_W, VID_H = P.VID_W, P.VID_H
VAR = 'ylp640_256'

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
pose256 = P.YoloPose(ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')
items = json.load(open('_t_stage1_045_deleted.json', encoding='utf-8'))


def crop_rect(b640):
    x0, y0, x1, y1 = b640
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * P.CROP_EXPAND
    sx = VID_W / W
    X, Y, S = cx * sx, cy * (VID_H / H), side * sx
    a = int(max(0, X - S / 2)); b = int(max(0, Y - S / 2))
    c = int(min(VID_W, X + S / 2)); d = int(min(VID_H, Y + S / 2))
    return a, b, c, d


def skel_stats(nb, kpn, p):
    kb = p['kpts']
    Hh = max((nb[3] - nb[1]) * 360, (p['bbox'][3] - p['bbox'][1]) * 360)
    sh = 0
    ds = []
    for j in range(17):
        if not (kpn[j][2] >= 0.4) or not (kb[j][2] >= 0.4):
            continue
        sh += 1
        ds.append(((((kpn[j][0] - kb[j][0]) * 640) ** 2 +
                    ((kpn[j][1] - kb[j][1]) * 360) ** 2) ** 0.5) / Hh)
    return (sh, sum(ds) / len(ds) if ds else 9)


cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
for r in items:
    fi = r['f']
    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ok, fr = cap.read()
    if not ok:
        print('%6.2fs 取帧失败' % (fi / 30)); continue
    a, b, c, d = crop_rect(r['bbox'])
    crop = fr[b:d, a:c]
    its, _ = pose256.infer(crop)
    cand = D['people'][VAR][fi][1]
    if not its:
        print('%6.2fs 分数 %.2f → 第二步在这块裁图里没找到人' % (fi / 30, r['score']))
        continue
    cw = c - a
    best = max(its, key=lambda z: z[1] - 0.002 * (
        abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
    sx, sy = VID_W / W, VID_H / H
    nb = [(best[0][0] + a) / sx, (best[0][1] + b) / sy,
          (best[0][2] + a) / sx, (best[0][3] + b) / sy]
    kpn = [[(q[0] + a) / VID_W, (q[1] + b) / VID_H, q[2]] for q in best[2]]
    rows = sorted((skel_stats(nb, kpn, p) + (j, p['score']) for j, p in enumerate(cand)),
                  key=lambda z: -z[0])
    sh, dev, j, sc = rows[0]
    print('%6.2fs 原分数 %.2f → 精修分数 %.2f | 最近框 #%d 分 %.2f 共点 %2d 平均差 %.4f  %s'
          % (fi / 30, r['score'], best[1], j, round(sc, 2), sh, dev,
             '同一个人的重复框' if (sh >= 4 and dev <= 0.06) else '★ 需要人工看'))
cap.release()
