# -*- coding: utf-8 -*-
"""视频核对：把可疑事件前后的画面导成九宫格，拼成对比图，人工判断是不是真挥拍。"""
import os
import subprocess

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VID = 'annot.mp4'
TMP = 'sig/_vc'
os.makedirs(TMP, exist_ok=True)

EVENTS = [
    ('FP 59.86', 59.86), ('FP 77.77', 77.77), ('FP 147.40', 147.40), ('FP 48.01', 48.01),
    ('FP 10.63', 10.63), ('FP 9.66', 9.66), ('FP 11.34', 11.34), ('FP 100.41', 100.41),
    ('FP 89.13', 89.13), ('FP 103.54', 103.54), ('FP 97.14', 97.14), ('FP 8.73', 8.73),
    ('HIT 92.44', 92.44), ('HIT 42.75', 42.75), ('HIT 152.68', 152.68), ('HIT 100.00', 100.00),
]


def grab(t, out):
    s = max(0, t - 0.45)
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % s, '-t', '0.9',
           '-i', VID, '-vf', 'fps=10,scale=240:135,tile=3x3', '-frames:v', '1', '-y', out]
    subprocess.run(cmd, check=True)


tiles = []
for i, (tag, t) in enumerate(EVENTS):
    p = os.path.join(TMP, 'e%02d.png' % i)
    if not os.path.exists(p):
        grab(t, p)
    img = cv2.imread(p)
    cv2.putText(img, tag, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (255, 255, 255), 2)
    tiles.append(img)

for g in range(4):
    batch = tiles[g * 4:(g + 1) * 4]
    if not batch:
        break
    top = np.hstack(batch[:2])
    bot = np.hstack(batch[2:4]) if len(batch) > 2 else np.zeros_like(top)
    out = np.vstack([top, bot])
    cv2.imwrite('sig/vcheck_%d.png' % g, out)
    print('sig/vcheck_%d.png' % g, out.shape, [e[0] for e in EVENTS[g * 4:(g + 1) * 4]])
