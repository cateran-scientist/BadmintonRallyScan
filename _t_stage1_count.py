# -*- coding: utf-8 -*-
"""只数「第一步出了多少框、每层删掉多少」，不做第二步精修（几秒一帧，快）。

为什么要单独数：上一版脚本里 `tri = [(bb,s,kp) for bb,s,kp in step05]` 复制了元组，
`id()` 跟 step05 里的元素对不上，于是「0.45 那层删了几个」被记成了「step05 全部」。
这里直接比较**框的内容**，不靠对象身份。
"""
import json, sys, time
import cv2
import numpy as np
from pathlib import Path

import pose_exp as P
import app_server as A

ROOT = Path(__file__).resolve().parent
W, H = P.W, P.H
VID_W, VID_H = P.VID_W, P.VID_H

SKIP = int(sys.argv[1]) if len(sys.argv) > 1 else 6

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
det = D['det_region']
P.DET = tuple(list(det) + [None] * (3 - len(det)))
DET = P.DET

pose640 = P.YoloPose(ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')


def infer_raw(model, img):
    blob, r, dx, dy = P.letterbox(img, model.size)
    out = model.req.infer({0: blob})
    arr = np.asarray(list(out.values())[0])[0].T
    items = []
    for row in arr:
        s = float(row[4])
        if s < P.PERSON_CONF:
            continue
        x, y, w, h = row[:4]
        items.append(([(x - w / 2 - dx) / r, (y - h / 2 - dy) / r,
                       (x + w / 2 - dx) / r, (y + h / 2 - dy) / r], s))
    return items


def keyof(bb):
    return tuple(round(float(v), 6) for v in bb)


cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
n_frames = int(round((P.T1 - P.T0) * P.FPS))
n_raw = n_05 = n_045 = n_kept = 0
d045 = []
skipped = 0
t0 = time.time()
for fi in range(n_frames):
    ok, fr = cap.read()
    if not ok:
        break
    if fi % SKIP:
        continue
    skipped += 1
    small = P.to_640(fr)
    x0 = y0 = 0
    sub = small
    if DET[0]:
        a0, b0, c0, d0 = [int(v) for v in DET[0]]
        a0, b0 = max(0, a0), max(0, b0)
        c0, d0 = min(W, c0), min(H, d0)
        if c0 - a0 >= 32 and d0 - b0 >= 32:
            sub = small[b0:d0, a0:c0].copy()
            x0, y0 = a0, b0
    if DET[1] is not None and len(DET[1]) >= 3:
        m = np.zeros(sub.shape[:2], np.uint8)
        q = np.round(np.asarray(DET[1], np.float32) - np.float32([x0, y0])).astype(np.int32)
        cv2.fillPoly(m, [q], 255)
        sub[m == 0] = 114

    raw = infer_raw(pose640, sub)
    n_raw += len(raw)
    step05 = P.nms(raw, 0.5)
    n_05 += len(step05)
    step045 = A._nms_people(step05, 0.45)
    n_045 += len(step045)
    # 按框内容比对，找出 0.45 真正删掉的
    kept = {keyof(it[0]) for it in step045}
    for bb, s in step05:
        if keyof(bb) not in kept:
            d045.append(dict(f=fi, score=round(float(s), 3),
                             bbox=[round(float(v), 5) for v in bb]))
    n_kept += len(step045)

cap.release()
print('\n抽样 %d 帧（每 %d 帧取一帧），用时 %.0fs' % (skipped, SKIP, time.time() - t0))
print('模型原始候选（置信≥%.2f）：%d 个（%.1f/帧）' % (P.PERSON_CONF, n_raw, n_raw / skipped))
print('NMS 0.5 后：            %d 个（%.2f/帧），删掉 %d（%.1f%%）'
      % (n_05, n_05 / skipped, n_raw - n_05, 100 * (n_raw - n_05) / max(1, n_raw)))
print('流水线 0.45 后：        %d 个（%.2f/帧），再删 %d'
      % (n_045, n_045 / skipped, n_05 - n_045))
print('\n0.45 真正删掉的框（%d 个）：' % len(d045))
for r in d045[:20]:
    print('  %6.2fs 分数 %.2f 框 %s' % (r['f'] / 30, r['score'], r['bbox']))
json.dump(d045, open('_t_stage1_045_deleted.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
